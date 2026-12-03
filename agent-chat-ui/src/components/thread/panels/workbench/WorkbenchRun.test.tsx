// The workbench's run entrypoints (C2b Task 1): whole graph, only this step,
// resume from here, and run up to here. Each has to reach POST /dag/submit
// with the right `target_step_id` / `scope`.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CANCEL_TIMEOUT_MS, RUN_LOOKUP_TIMEOUT_MS } from "@/lib/cancel-run";
import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


vi.mock("sonner", () => ({
  toast: Object.assign(vi.fn(() => "toast-id"), {
    success: vi.fn(), error: vi.fn(), warning: vi.fn(), dismiss: vi.fn(),
  }),
}));

// The canvas is covered elsewhere; here it only has to list the steps, show the
// run status the panel hands it, and let a click select one.
vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    {
      steps,
      nodeStatusByStep,
      onNodeClick,
    }: {
      steps: { step_id: string; tool: string }[];
      nodeStatusByStep: Map<string, { status: string; queued?: boolean }>;
      onNodeClick: (id: string) => void;
    },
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
        createElement(
          "div",
          {
            key: s.step_id,
            "data-testid": `wb-node-${s.step_id}`,
            "data-status": nodeStatusByStep.get(s.step_id)?.status ?? "",
            "data-queued": nodeStatusByStep.get(s.step_id)?.queued ? "1" : "",
            onClick: () => onNodeClick(s.step_id),
          },
          s.tool,
        ),
      ),
    );
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

function tool(name: string, family: string[]): RegistryTool {
  return {
    name, label: `L:${name}`, summary: `about ${name}`, family, version: "1",
    origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [],
  };
}

const TOOLS = [
  tool("msconvert", ["convert", "bottom-up"]),
  tool("topfd", ["top-down", "deconvolution"]),
  tool("toppic", ["top-down", "search-engine"]),
];

/** One bottom-up tab holding A→B→C plus the dataset to run it against. */
function runnableDoc(templateId?: string, withSamples = false): GraphDocV3 {
  const tab: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "Run me", origin: "user",
    steps: [
      { step_id: "A", tool: "msconvert" },
      { step_id: "B", tool: "topfd" },
      { step_id: "C", tool: "toppic" },
    ],
    edges: [{ from: "A", to: "B" }, { from: "B", to: "C" }],
    positions: {}, runs: [], selection: [],
    raw_paths: ["/data/x.raw", "/data/db.fasta"],
    ...(templateId ? { template_id: templateId } : {}),
    ...(withSamples ? { samples: { manifest_id: "m1", version: 1, excluded: [] } } : {}),
  } as GraphTab;
  return {
    schema_version: 3,
    active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [tab],
    updated_at: "u0",
  };
}

type SubmitReply = {
  ok: boolean; message?: string; code?: string;
  /** a refusal's full answer: the HTTP status and the body as the backend wrote it */
  status?: number; body?: Record<string, unknown>;
};

/** `/dag-tab-status` rows, keyed by step id — how the panel learns a run is
 *  still in flight. */
type StatusRows = Record<
  string,
  {
    node_id: string | null;
    status: string;
    queued?: boolean;
    output_files?: string[];
    resolved_inputs?: unknown[];
    error_code?: string;
    error_message?: string;
  }
>;

function stubBackend(
  submitReply: SubmitReply = { ok: true },
  status: StatusRows = {},
  cancelStatus = 202,
  extra: {
    templateId?: string;
    preflight?: unknown;
    /** unfinished runs the run history lists (default: one, "jg-live") */
    groups?: string[];
    /** HTTP status per group for the whole-run cancel (default: cancelStatus) */
    cancelByGroup?: Record<string, number>;
    /** the run-history lookup never answers (until aborted) */
    runsHang?: boolean;
    submitThrows?: boolean;
    /** the answer to a whole-run cancel (default: two steps stopped) */
    cancelBody?: Record<string, unknown>;
    /** `run` of /dag-tab-status: the tab's latest run on the run table (G5) */
    run?: { job_group_id: string; state: string; decision?: { pass: number; failed_count: number } } | null;
    /** the answer of GET /dag/runs/{id}/decision (P3-D2) */
    decision?: unknown;
    /** the POST of a decision never gets an answer */
    decisionPostThrows?: boolean;
    /** runs when the preflight is asked, before it answers */
    onPreflight?: () => void;
  } = {},
) {
  let stored = runnableDoc(extra.templateId, extra.decision !== undefined);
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
    if (url.includes("/dag/preflight")) {
      extra.onPreflight?.();
      if (extra.preflight) return ok(extra.preflight);
      return ok({
        valid: true, errors: [], warnings: [],
        execution_plan: { requires_confirmation: false, implicit_dependencies: [] },
      });
    }
    if (url.includes("/dag/submit")) {
      if (extra.submitThrows) throw new TypeError("network down");
      if (submitReply.ok) {
        return ok({ ok: true, pre_ref: { job_group_id: "jg1", node_id: "n1", template_id: "tpl" } });
      }
      const refusal = submitReply.body
        ?? { ok: false, error_code: submitReply.code ?? "RUNTIME_ERROR", message: submitReply.message };
      return { ok: false, status: submitReply.status ?? 400, json: async () => refusal } as Response;
    }
    if (url.includes("/dag-tab-status")) {
      return ok({ steps: status, rev: "r1", ...(extra.run !== undefined ? { run: extra.run } : {}) });
    }
    if (/\/api\/dag-tab-runs(\?|$)/.test(url)) {
      if (extra.runsHang) {
        return new Promise<Response>((_res, rej) => {
          init?.signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
        });
      }
      return ok({
        runs: [
          { run_id: "r-old", job_group_id: "jg-old", finished_at: "2026-10-01T00:00:00Z" },
          ...(extra.groups ?? ["jg-live"]).map((g) => ({ run_id: `r-${g}`, job_group_id: g, finished_at: null })),
        ],
      });
    }
    if (/\/api\/dag\/runs\/[^/]+\/decision$/.test(url) && extra.decisionPostThrows && init?.method === "POST") {
      throw new TypeError("connection reset");
    }
    if (/\/api\/dag\/runs\/[^/]+\/decision$/.test(url) && extra.decision !== undefined) {
      return ok(init?.method === "POST" ? { ok: true, state: "RUNNING", pass: 2 } : extra.decision);
    }
    // Whole-run cancel (P0-6a). cancelStatus 404 = the backend knows no such run.
    if (/\/api\/dag\/runs\/[^/]+\/cancel$/.test(url)) {
      const group = url.split("/dag/runs/")[1].split("/")[0];
      const code = extra.cancelByGroup?.[group] ?? cancelStatus;
      if (code === 0) throw new TypeError("network down");
      return {
        ok: code < 300,
        status: code,
        json: async () => extra.cancelBody
          ?? ({ ok: true, job_group_id: "jg-live", nodes_cancelled: ["node-B", "node-C"], task_cancelled: true }),
      } as Response;
    }
    if (/\/api\/nodes\/[^/]+\/cancel$/.test(url)) {
      return {
        ok: cancelStatus < 300,
        status: cancelStatus,
        json: async () => ({ node_id: "x", status: "CANCEL_REQUESTED" }),
      } as Response;
    }
    if (url.includes("/api/nodes")) return ok({ nodes: [] });
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return {
    fetchMock,
    saved: () => stored,
    /** another window moved the stored tab to another manifest (P3-D2) */
    swapManifest: () => {
      stored = {
        ...stored,
        tabs: stored.tabs.map((t) => ({ ...t, samples: { manifest_id: "m2", version: 1, excluded: [] } }) as GraphTab),
      };
    },
  };
}

/** The bodies POSTed to /dag/submit, in order. */
function submitBodies(fetchMock: ReturnType<typeof vi.fn>): Record<string, unknown>[] {
  return fetchMock.mock.calls
    .filter(([u]) => String(u).includes("/dag/submit"))
    .map(([, i]) => JSON.parse(String((i as RequestInit).body)));
}

async function ready() {
  await screen.findByTestId("wb-node-A");
}

/** Open the scope menu beside 运行 and return one of its entries. */
async function scopeItem(label: string) {
  fireEvent.click(screen.getByRole("button", { name: "选择运行范围" }));
  return screen.findByRole("menuitem", { name: label });
}

describe("WorkbenchPanel run entrypoints", () => {
  beforeEach(() => {
    // Drop any previous stub BEFORE a test mounts. Vitest runs afterEach in
    // reverse order and Testing Library's cleanup goes last, so unstubbing
    // there would let an unmount's debounced flush hit the real fetch.
    vi.unstubAllGlobals();
  });

  afterEach(() => {
    cleanup();
    resetToolRegistry();
    // 停止运行的用例用 spyOn 换掉了 window.confirm，别让它漏进后面的用例。
    vi.restoreAllMocks();
  });

  it("runs the whole graph with no target step", async () => {
    const { fetchMock } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    const body = submitBodies(fetchMock)[0];
    expect(body.target_step_id ?? null).toBeNull();
    expect(body.tab_id).toBe("t1");
    // The fasta is split out of raw_paths, not run as a spectra input.
    expect(body.raw_paths).toEqual(["/data/x.raw"]);
    expect(body.fasta_path).toBe("/data/db.fasta");
  });

  it.each([
    ["仅运行此步", "single"],
    ["从此步运行", "forward"],
    ["运行至此步", "to_target"],
  ])("%s sends scope=%s anchored on the selected step", async (label, scope) => {
    const { fetchMock } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByTestId("wb-node-B"));
    fireEvent.click(await scopeItem(label));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    expect(submitBodies(fetchMock)[0]).toMatchObject({
      target_step_id: "B",
      scope,
      tab_id: "t1",
    });
    // Choosing closes the menu.
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("runs just the selected step from the inspector head", async () => {
    const { fetchMock } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByTestId("wb-node-B"));
    fireEvent.click(await screen.findByTestId("nd-run-step"));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    expect(submitBodies(fetchMock)[0]).toMatchObject({ target_step_id: "B", scope: "single" });
  });

  it("is one 运行 button, still named 运行整图 for assistive tech and the browser suite", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    const main = screen.getByRole("button", { name: "运行整图" });
    expect(main).toHaveTextContent("运行");
    // The scoped runs live in the menu, not as buttons of their own.
    expect(screen.queryByRole("button", { name: "仅运行此步" })).toBeNull();
    expect(screen.getByRole("button", { name: "选择运行范围" })).toHaveAttribute(
      "aria-expanded", "false",
    );
  });

  it("offers the scoped runs only once a step is selected", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    await scopeItem("运行整图");
    expect(screen.getByRole("menu")).toHaveTextContent("请先在画布中选中步骤");
    expect(screen.getByRole("menuitem", { name: "运行整图" })).not.toBeDisabled();
    for (const label of ["仅运行此步", "从此步运行", "运行至此步"]) {
      expect(screen.getByRole("menuitem", { name: label })).toBeDisabled();
    }
    // Keyboard: the first enabled entry has focus.
    expect(screen.getByRole("menuitem", { name: "运行整图" })).toHaveFocus();
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    expect(screen.queryByRole("menu")).toBeNull();

    fireEvent.click(screen.getByTestId("wb-node-B"));
    await scopeItem("运行整图");
    for (const label of ["仅运行此步", "从此步运行", "运行至此步"]) {
      await waitFor(() =>
        expect(screen.getByRole("menuitem", { name: label })).not.toBeDisabled(),
      );
    }
    fireEvent.keyDown(screen.getByRole("menu"), { key: "ArrowDown" });
    expect(screen.getByRole("menuitem", { name: "仅运行此步" })).toHaveFocus();
  });

  it("closes the scope menu on Esc (focus back on the arrow) and on a click outside", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    await scopeItem("运行整图");
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    expect(screen.queryByRole("menu")).toBeNull();
    expect(screen.getByRole("button", { name: "选择运行范围" })).toHaveFocus();

    await scopeItem("运行整图");
    fireEvent.mouseDown(document.body);
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
  });

  // B16: 页眉只有 运行 / 范围 / 全屏，运行开始后没有停止入口。
  it("offers no stop while nothing is running", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    expect(screen.queryByTestId("wb-stop")).toBeNull();
  });

  // B22: the panel handed the canvas an always-empty status map, so a node card
  // never showed running / done / failed — only the inspector's Logs tab did.
  it("passes each step's run status to the canvas", async () => {
    stubBackend({ ok: true }, {
      A: { node_id: "node-A", status: "COMPLETED", output_files: [], resolved_inputs: [] },
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    await waitFor(() =>
      expect(screen.getByTestId("wb-node-A")).toHaveAttribute("data-status", "COMPLETED"),
    );
    expect(screen.getByTestId("wb-node-B")).toHaveAttribute("data-status", "RUNNING");
    expect(screen.getByTestId("wb-node-C")).toHaveAttribute("data-status", "");
  });

  it("cancels the whole run through the group endpoint, after confirming", async () => {
    const { fetchMock } = stubBackend({ ok: true }, {
      A: { node_id: "node-A", status: "COMPLETED", output_files: [], resolved_inputs: [] },
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
      C: { node_id: "node-C", status: "PENDING", output_files: [], resolved_inputs: [] },
    });
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    const stop = await screen.findByTestId("wb-stop");
    const groupCancels = () =>
      fetchMock.mock.calls.filter(([u]) => /\/api\/dag\/runs\/[^/]+\/cancel$/.test(String(u)));

    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    fireEvent.click(stop);
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(groupCancels()).toHaveLength(0);

    confirm.mockReturnValue(true);
    fireEvent.click(stop);
    // One request for the one unfinished run; the finished run is left alone,
    // and no per-node cancel is sent.
    await waitFor(() => expect(groupCancels()).toHaveLength(1));
    expect(String(groupCancels()[0][0])).toBe("/api/dag/runs/jg-live/cancel");
    expect(fetchMock.mock.calls.some(([u]) => /\/api\/nodes\/[^/]+\/cancel$/.test(String(u)))).toBe(false);
    expect(JSON.parse(String((groupCancels()[0][1] as RequestInit).body))).toMatchObject({
      reason: "用户在工作台停止了运行",
    });
    await waitFor(() =>
      expect(vi.mocked(toast.success)).toHaveBeenCalledWith("已取消运行，共停止 2 个步骤。"),
    );
  });

  it("explains a 404 from the whole-run cancel", async () => {
    stubBackend({ ok: true }, {
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
    }, 404);
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(await screen.findByTestId("wb-stop"));

    await waitFor(() =>
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith(
        "未找到该运行。后端可能已重启，运行已不在进行，请刷新后查看实际状态。",
      ),
    );
  });

  it("says so when the cancel request cannot be sent", async () => {
    stubBackend({ ok: true }, {
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
    }, 0);
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(await screen.findByTestId("wb-stop"));

    await waitFor(() =>
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith("取消失败（网络错误），请稍后重试。"),
    );
  });

  it("reports a cancel that stopped one run but not the other as a failure, with the reason", async () => {
    stubBackend({ ok: true }, {
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
    }, 202, { groups: ["jg-1", "jg-2"], cancelByGroup: { "jg-2": 404 } });
    const { toast } = await import("sonner");
    vi.mocked(toast.success).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(await screen.findByTestId("wb-stop"));
    await waitFor(() =>
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith(
        expect.stringContaining("另有 1 个运行未能取消：未找到该运行"),
      ),
    );
    expect(vi.mocked(toast.success)).not.toHaveBeenCalled();
  });

  it("does not stay on 正在停止 when the run-history lookup never answers", async () => {
    stubBackend({ ok: true }, {
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
    }, 202, { runsHang: true });
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(await screen.findByTestId("wb-stop"));
    expect(screen.getByTestId("wb-stop")).toBeDisabled();
    // The lookup is cut off at its own limit and says so; the button is free again.
    await waitFor(
      () => expect(vi.mocked(toast.error)).toHaveBeenCalledWith(expect.stringContaining("超过 35 秒未收到答复")),
      { timeout: 15000 },
    );
    await waitFor(() => expect(screen.getByTestId("wb-stop")).not.toBeDisabled());
  }, 25000);

  it("tells the user when the submit gets no answer after its resends", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    try {
      stubBackend({ ok: true }, {}, 202, { submitThrows: true });
      const { toast } = await import("sonner");
      render(<WorkbenchPanel threadId="t1" />);
      await vi.waitFor(() => expect(screen.getByTestId("wb-node-A")).toBeTruthy());
      fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
      await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith(expect.stringContaining("运行可能已经开始"));
    } finally {
      vi.useRealTimers();
    }
  });

  it("does not submit a graph that was closed while the preflight was out", async () => {
    let close: () => void = () => {};
    const { fetchMock } = stubBackend({ ok: true }, {}, 202, { onPreflight: () => close() });
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    close = () => fireEvent.click(screen.getByRole("button", { name: "关闭 Run me" }));
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() =>
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith(expect.stringContaining("该流程已被关闭，未提交运行")),
    );
    expect(submitBodies(fetchMock)).toHaveLength(0);
  });

  it("sends one idempotency key per click on 运行", async () => {
    const { fetchMock } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(2));
    const [a, b] = submitBodies(fetchMock).map((x) => x.idempotency_key);
    expect(typeof a).toBe("string");
    expect(typeof b).toBe("string");
    expect(a).not.toBe(b);
  });

  it("shows the backend's own message when the upstream has no products yet", async () => {
    const message =
      "step B 的上游尚无已完成产物，无法续跑；请先运行上游或改跑整图";
    const { fetchMock } = stubBackend({ ok: false, message });
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByTestId("wb-node-B"));
    fireEvent.click(await scopeItem("从此步运行"));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    await waitFor(() =>
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith(
        expect.stringContaining(message),
      ),
    );
  });

  it("sends the template a graph was loaded from, so its data requirements apply", async () => {
    const { fetchMock } = stubBackend({ ok: true }, {}, 202, { templateId: "fp-basic-search" });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    expect(submitBodies(fetchMock)[0].template_id).toBe("fp-basic-search");
    const preflights = fetchMock.mock.calls.filter(([u]) => String(u).includes("/dag/preflight"));
    expect(JSON.parse(String((preflights[0][1] as RequestInit).body)).template_id).toBe(
      "fp-basic-search",
    );
  });

  it("sends no template_id for a graph built by hand", async () => {
    const { fetchMock } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    expect(submitBodies(fetchMock)[0]).not.toHaveProperty("template_id");
  });

  it("writes a refused submit in words, with the path and the numbers kept", async () => {
    const { fetchMock } = stubBackend({
      ok: false,
      code: "INVALID_DAG",
      message:
        "run refused before it started: [INPUT_TRUNCATED] /data/x.mzML is cut off after 1.2 GB; [DISK_LOW] need about 3.00 GB, only 1.0 GB left",
    });
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));

    await waitFor(() => expect(submitBodies(fetchMock)).toHaveLength(1));
    await waitFor(() =>
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith(
        expect.stringContaining("输入文件不完整：/data/x.mzML is cut off after 1.2 GB"),
      ),
    );
    expect(vi.mocked(toast.error)).toHaveBeenCalledWith(
      expect.stringContaining("磁盘剩余空间不足：need about 3.00 GB, only 1.0 GB left"),
    );
  });

  it("writes a preflight error that carries a code in words as well", async () => {
    const { fetchMock } = stubBackend({ ok: true }, {}, 202, {
      preflight: {
        valid: false,
        errors: [
          { severity: "error", code: "TOOL_UNAVAILABLE", field: "steps.B.tool", message: "找不到程序 topfd" },
        ],
        warnings: [],
        execution_plan: { requires_confirmation: false, implicit_dependencies: [] },
      },
    });
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));

    await waitFor(() =>
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith(
        expect.stringContaining("所用工具在本机不可用：找不到程序 topfd"),
      ),
    );
    expect(submitBodies(fetchMock)).toHaveLength(0);
  });

  // PF-3: a step the run never reached has no node, only a reason.
  it("shows why a step with no node did not run, on the canvas and in the inspector", async () => {
    stubBackend({ ok: true }, {
      B: {
        node_id: null, status: "SUBMIT_FAILED", output_files: [], resolved_inputs: [],
        error_code: "SUBMIT_FAILED", error_message: "找不到程序 topfd",
      },
      C: {
        node_id: null, status: "SKIPPED", output_files: [], resolved_inputs: [],
        error_code: "SKIPPED", error_message: "上游步骤 B 未能提交，本步骤未执行",
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();

    await waitFor(() =>
      expect(screen.getByTestId("wb-node-B")).toHaveAttribute("data-status", "SUBMIT_FAILED"),
    );
    expect(screen.getByTestId("wb-node-C")).toHaveAttribute("data-status", "SKIPPED");

    fireEvent.click(screen.getByTestId("wb-node-B"));
    fireEvent.click(await screen.findByRole("tab", { name: "运行" }));
    expect(await screen.findByTestId("failure-body-0")).toHaveTextContent("找不到程序 topfd");
    fireEvent.click(screen.getByTestId("wb-node-C"));
    await waitFor(() =>
      expect(screen.getByTestId("failure-body-0")).toHaveTextContent("上游步骤 B 未能提交"),
    );
    expect(screen.getByTestId("failure-section")).toHaveTextContent("未执行原因");
  });

  // ── E1: a queued step is told apart, and a stop says how many wait for room ──
  it("E1: hands the canvas the queued flag, and the stop confirmation counts the steps waiting for room", async () => {
    stubBackend({ ok: true }, {
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
      C: { node_id: "node-C", status: "PENDING", queued: true, output_files: [], resolved_inputs: [] },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    await waitFor(() =>
      expect(screen.getByTestId("wb-node-C")).toHaveAttribute("data-queued", "1"),
    );
    expect(screen.getByTestId("wb-node-C")).toHaveAttribute("data-status", "PENDING");
    expect(screen.getByTestId("wb-node-B")).toHaveAttribute("data-queued", "");

    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    fireEvent.click(await screen.findByTestId("wb-stop"));
    expect(confirm).toHaveBeenCalledWith(
      "确认停止当前运行？进行中 1 项，等待资源 1 项。已写出的中间结果会保留。",
    );
  });

  it("E1: with nothing waiting for room the stop confirmation keeps its own wording", async () => {
    stubBackend({ ok: true }, {
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
      C: { node_id: "node-C", status: "PENDING", output_files: [], resolved_inputs: [] },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    fireEvent.click(await screen.findByTestId("wb-stop"));
    expect(confirm).toHaveBeenCalledWith("确认停止正在运行的 2 个步骤？已写出的中间结果会保留。");
    await waitFor(() =>
      expect(screen.getByTestId("wb-node-C")).toHaveAttribute("data-status", "PENDING"),
    );
  });

  // ── E2: refusals of the run table, and the way out of RUN_ACTIVE ──────────
  const runActive = (extraBody: Record<string, unknown> = {}) => ({
    ok: false, status: 409,
    body: { ok: false, error_code: "RUN_ACTIVE", message: "[RUN_ACTIVE] x", codes: ["RUN_ACTIVE"], ...extraBody },
  });
  const actionOf = (toastError: ReturnType<typeof vi.fn>) =>
    (toastError.mock.calls.at(-1)?.[1] as { action?: { label: string; onClick: () => void } } | undefined)?.action;

  it("E2: a tab that already has a run says so in words, and offers 取消当前运行", async () => {
    const { fetchMock } = stubBackend(runActive());
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(vi.mocked(toast.error)).toHaveBeenCalled());
    const [message] = vi.mocked(toast.error).mock.calls.at(-1)!;
    expect(message).toContain("该流程已有一次运行在进行，请等待其结束，或先取消当前运行。");
    expect(String(message)).not.toContain("RUN_ACTIVE");
    const action = actionOf(vi.mocked(toast.error));
    expect(action?.label).toBe("取消当前运行");

    // No node of the tab is going yet (the run only just began), so the way out
    // cannot depend on the stop button: it asks the run history.
    expect(screen.queryByTestId("wb-stop")).toBeNull();
    action!.onClick();
    await waitFor(() =>
      expect(fetchMock.mock.calls.some(([u]) => String(u) === "/api/dag/runs/jg-live/cancel")).toBe(true),
    );
    await waitFor(() =>
      expect(vi.mocked(toast.success)).toHaveBeenCalledWith("已取消运行，共停止 2 个步骤。"),
    );
  });

  it("E2: when the refusal names the active run, that run is cancelled without a history lookup", async () => {
    const { fetchMock } = stubBackend(runActive({ job_group_id: "jg-active" }));
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(actionOf(vi.mocked(toast.error))).toBeDefined());
    actionOf(vi.mocked(toast.error))!.onClick();
    await waitFor(() =>
      expect(fetchMock.mock.calls.some(([u]) => String(u) === "/api/dag/runs/jg-active/cancel")).toBe(true),
    );
    expect(fetchMock.mock.calls.some(([u]) => /\/api\/dag-tab-runs(\?|$)/.test(String(u)))).toBe(false);
  });

  it("fix1-N2: cancelling a run the refusal named leaves no lookup timer behind", async () => {
    const set = vi.spyOn(globalThis, "setTimeout");
    const clr = vi.spyOn(globalThis, "clearTimeout");
    try {
      stubBackend(runActive({ job_group_id: "jg-active" }));
      const { toast } = await import("sonner");
      vi.mocked(toast.error).mockClear();
      vi.mocked(toast.success).mockClear();
      render(<WorkbenchPanel threadId="t1" />);
      await ready();
      fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
      await waitFor(() => expect(actionOf(vi.mocked(toast.error))).toBeDefined());
      set.mockClear();
      clr.mockClear();
      actionOf(vi.mocked(toast.error))!.onClick();
      await waitFor(() => expect(vi.mocked(toast.success)).toHaveBeenCalled());
      const lookup = Math.min(RUN_LOOKUP_TIMEOUT_MS, CANCEL_TIMEOUT_MS);
      const made = set.mock.calls
        .map((c, i) => ({ delay: c[1], id: set.mock.results[i].value }))
        .filter((x) => x.delay === lookup);
      const cleared = clr.mock.calls.map((c) => c[0]);
      for (const m of made) expect(cleared).toContain(m.id);
    } finally {
      set.mockRestore();
      clr.mockRestore();
    }
  });

  it("E2: the cancel entry is decided by the code, not by the wording", async () => {
    stubBackend({ ok: false, status: 500, body: {
      ok: false, error_code: "RUNTIME_ERROR", message: "[RUN_ACTIVE] 该流程已有运行在进行，请等待或先取消",
    } });
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(vi.mocked(toast.error)).toHaveBeenCalled());
    expect(actionOf(vi.mocked(toast.error))).toBeUndefined();
  });

  it("E2: a graph edited since it was read is refused in words, with no cancel entry", async () => {
    stubBackend({ ok: false, status: 409, body: {
      ok: false, error_code: "STALE_TAB_VERSION", message: "[STALE_TAB_VERSION] tab is at version 7", codes: ["STALE_TAB_VERSION"],
    } });
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(vi.mocked(toast.error)).toHaveBeenCalled());
    const [message] = vi.mocked(toast.error).mock.calls.at(-1)!;
    expect(message).toContain("该流程在提交前已被修改，请重新载入后再运行。");
    expect(actionOf(vi.mocked(toast.error))).toBeUndefined();
  });

  it("E2: a run record that could not be written says the run did not start", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    try {
      stubBackend({ ok: false, status: 503, body: {
        ok: false, error_code: "RUN_RECORD_FAILED", message: "[RUN_RECORD_FAILED] database is locked", codes: ["RUN_RECORD_FAILED"],
      } });
      const { toast } = await import("sonner");
      vi.mocked(toast.error).mockClear();
      render(<WorkbenchPanel threadId="t1" />);
      await vi.waitFor(() => expect(screen.getByTestId("wb-node-A")).toBeTruthy());
      fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
      // The two resends with the same key (dag-run) come first; the answer is the last 503.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000);
      });
      expect(vi.mocked(toast.error)).toHaveBeenCalled();
      const [message] = vi.mocked(toast.error).mock.calls.at(-1)!;
      expect(message).toContain("运行记录暂时无法写入，本次运行没有启动。请稍后重试。");
      expect(String(message)).not.toContain("database is locked");
    } finally {
      vi.useRealTimers();
    }
  });

  it("E2: a cancel the backend only registered (another process runs it) is not reported as stopped", async () => {
    stubBackend({ ok: true }, {
      B: { node_id: "node-B", status: "RUNNING", output_files: [], resolved_inputs: [] },
    }, 200, { cancelBody: { ok: true, nodes_cancelled: [], task_cancelled: false, foreign_owner: true, message: "x" } });
    const { toast } = await import("sonner");
    vi.mocked(toast.success).mockClear();
    vi.mocked(toast.error).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(await screen.findByTestId("wb-stop"));
    const words = "该运行由另一个后端进程执行。已登记取消请求，但本进程无法终止它，请稍后刷新查看状态。";
    await waitFor(() => {
      const shown = [...vi.mocked(toast.error).mock.calls, ...vi.mocked(toast.warning).mock.calls].map((c) => c[0]);
      expect(shown).toContain(words);
    });
    expect(vi.mocked(toast.success)).not.toHaveBeenCalled();
  });

  // ── G5: the run table's own state, for a run that has no node yet ─────────
  it("G5: a run that is queued on the run table gets a stop even before any step has a node", async () => {
    const { fetchMock } = stubBackend({ ok: true }, {}, 202, {
      run: { job_group_id: "jg-q", state: "QUEUED" }, groups: [],
    });
    const { toast } = await import("sonner");
    vi.mocked(toast.success).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    const stop = await screen.findByTestId("wb-stop");
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(stop);
    expect(confirm).toHaveBeenCalledWith("确认取消当前运行？尚未开始的步骤不会再运行，已写出的中间结果会保留。");
    // The history lists no unfinished run, so the run named by the status is the one cancelled.
    await waitFor(() =>
      expect(fetchMock.mock.calls.some(([u]) => String(u) === "/api/dag/runs/jg-q/cancel")).toBe(true),
    );
  });

  it("fix1-N1: a run that waits for a decision is still a run in progress, and has a stop", async () => {
    stubBackend({ ok: true }, {}, 202, { run: { job_group_id: "jg-n", state: "NEEDS_DECISION" }, groups: [] });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    expect(await screen.findByTestId("wb-stop")).toBeTruthy();
  });

  it("P3-D2: a run that waits for a decision shows the failed samples, and the graph's dot says so", async () => {
    stubBackend({ ok: true }, {}, 202, {
      run: { job_group_id: "jg-n", state: "NEEDS_DECISION", decision: { pass: 1, failed_count: 2 } },
      decision: {
        state: "NEEDS_DECISION", pass: 1, history: [],
        offered: {
          failed: [
            { step_id: "convert", sample_key: "S2", error_code: "EXIT_3", error_message: "cannot read S2.raw" },
            { step_id: "convert", sample_key: "S5", error_code: "EXIT_3", error_message: "cannot read S5.raw" },
          ],
          skipped_steps: [], options: ["retry_failed", "exclude_and_continue"],
        },
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    const rows = await screen.findAllByTestId("wb-decision-row");
    expect(rows.map((r) => r.getAttribute("data-sample"))).toEqual(["S2", "S5"]);
    expect(screen.getByTestId("wb-decision")).toHaveTextContent("cannot read S5.raw");
    expect(screen.getAllByRole("img", { name: "待决策" }).length).toBeGreaterThan(0);
  });

  it("P3-D2: the graph's exclusion goes through the one save channel, with the run's manifest and an unsaved edit of the same tab", async () => {
    const { fetchMock } = stubBackend({ ok: true }, {}, 202, {
      run: { job_group_id: "jg-n", state: "NEEDS_DECISION", decision: { pass: 1, failed_count: 1 } },
      decision: {
        state: "NEEDS_DECISION", pass: 1, history: [], samples: { manifest_id: "m1", version: 1 },
        offered: {
          failed: [{ step_id: "A", sample_key: "S2", error_code: "EXIT_3", error_message: "cannot read S2.raw" }],
          skipped_steps: [], options: ["retry_failed", "exclude_and_continue"],
        },
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => {
      const put = fetchMock.mock.calls.find(([u, i]) => String(u).includes("/graph-docs") && (i as RequestInit | undefined)?.method === "PUT");
      expect(put).toBeTruthy();
      const doc = JSON.parse(String((put![1] as RequestInit).body)).doc as GraphDocV3;
      expect((doc.tabs[0] as unknown as { samples: { excluded: string[] } }).samples.excluded).toEqual(["S2"]);
    }, { timeout: 5000 }); // ~120 ms alone; the 1 s default was missed once under the full suite's load
  });

  it("P3-D2 fix2: the way to exclude from the graph outlives the decision strip when the answer to the decision was lost", async () => {
    const run = { job_group_id: "jg-n", state: "NEEDS_DECISION", decision: { pass: 1, failed_count: 1 } };
    stubBackend({ ok: true }, {}, 202, {
      run,
      decisionPostThrows: true,
      decision: {
        state: "NEEDS_DECISION", pass: 1, history: [], samples: { manifest_id: "m1", version: 1 },
        offered: {
          failed: [{ step_id: "A", sample_key: "S2", error_code: "EXIT_3", error_message: "cannot read S2.raw" }],
          skipped_steps: [], options: ["retry_failed", "exclude_and_continue"],
        },
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    expect(await screen.findByTestId("wb-decision-remedy", undefined, { timeout: 8000 })).toHaveTextContent("尚未确认");
    run.state = "RUNNING"; // the run went on; the strip goes with the next status answer
    await waitFor(() => expect(screen.queryByTestId("wb-decision")).toBeNull(), { timeout: 5000 });
    expect(screen.getByTestId("wb-decision-remedy-go")).toBeTruthy();
  });

  it("P3-D2 fix4: a manifest found changed after the exclusion was queued: the old one is never written back", async () => {
    const { fetchMock, saved, swapManifest } = stubBackend({ ok: true }, {}, 202, {
      run: { job_group_id: "jg-n", state: "NEEDS_DECISION", decision: { pass: 1, failed_count: 1 } },
      decision: {
        state: "NEEDS_DECISION", pass: 1, history: [], samples: { manifest_id: "m1", version: 1 },
        offered: {
          failed: [{ step_id: "A", sample_key: "S7", error_code: "EXIT_3", error_message: "cannot read S7.raw" }],
          skipped_steps: [], options: ["retry_failed", "exclude_and_continue"],
        },
      },
    });
    const base = fetchMock.getMockImplementation()!;
    let swapped = false;
    const afterSwap: string[] = [];
    fetchMock.mockImplementation(async (u: RequestInfo | URL, i?: RequestInit) => {
      const r = await base(u, i);
      if (String(u).includes("/graph-docs") && i?.method === "PUT") {
        const body = String(i.body);
        if (swapped) afterSwap.push(JSON.stringify((JSON.parse(body).doc.tabs[0] as { samples?: { manifest_id?: string } }).samples?.manifest_id));
        if (!swapped && body.includes('"excluded":["S7"]')) { swapped = true; swapManifest(); }
      }
      return r;
    });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(swapped).toBe(true), { timeout: 8000 });
    await new Promise((r) => setTimeout(r, 2500));
    expect(afterSwap).not.toContain('"m1"');
    expect((saved().tabs[0] as unknown as { samples: { manifest_id: string } }).samples.manifest_id).toBe("m2");
  });

  it("G5: a finished run, or one already being cancelled, offers no stop", async () => {
    stubBackend({ ok: true }, {}, 202, { run: { job_group_id: "jg-d", state: "COMPLETED" } });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    await waitFor(() => expect(screen.queryByTestId("wb-stop")).toBeNull());
    cleanup();
    stubBackend({ ok: true }, {}, 202, { run: { job_group_id: "jg-c", state: "CANCEL_REQUESTED" } });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByTestId("wb-stop")).toBeNull();
  });

  // ── E6: a refusal about input files lists them ────────────────────────────
  const badFiles = [{ path: "/data/x.raw", reason: "[INPUT_EMPTY] /data/x.raw 为空" }];
  const preflightWithFiles = (errors: { severity: string; code: string; field: string; message: string }[]) => ({
    valid: false, errors, warnings: [],
    execution_plan: { requires_confirmation: false, implicit_dependencies: [] },
    bad_files: badFiles, ok_files: ["/data/db.fasta"], resubmit_without_bad_files: false,
  });

  it("E6: a preflight that refuses on files lists the failed and the passed files, not one long toast", async () => {
    const { fetchMock } = stubBackend({ ok: true }, {}, 202, {
      preflight: preflightWithFiles([
        { severity: "error", code: "INPUT_EMPTY", field: "raw_paths", message: "/data/x.raw 为空" },
      ]),
    });
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    const panel = await screen.findByTestId("wb-refusal-files");
    expect(panel).toHaveTextContent("x.raw");
    expect(panel).toHaveTextContent("输入文件为空");
    expect(screen.getByTestId("wb-refusal-ok")).toHaveTextContent("db.fasta");
    // The backend said the rest cannot go ahead as it is, so the strip does not promise it.
    expect(panel).toHaveTextContent("请先处理上述问题后再运行。");
    expect(panel.textContent).not.toContain("可以重新提交");
    // Everything the toast would say is in the list already.
    expect(vi.mocked(toast.error)).not.toHaveBeenCalled();
    expect(submitBodies(fetchMock)).toHaveLength(0);
  });

  it("E6: a problem that is not about a file still gets its toast beside the list", async () => {
    stubBackend({ ok: true }, {}, 202, {
      preflight: preflightWithFiles([
        { severity: "error", code: "INPUT_EMPTY", field: "raw_paths", message: "/data/x.raw 为空" },
        { severity: "error", code: "DISK_LOW", field: "output", message: "剩余 1 GB" },
      ]),
    });
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await screen.findByTestId("wb-refusal-files");
    await waitFor(() => expect(vi.mocked(toast.error)).toHaveBeenCalled());
    const shown = String(vi.mocked(toast.error).mock.calls.at(-1)![0]);
    expect(shown).toContain("磁盘剩余空间不足");
    expect(shown).not.toContain("输入文件为空");
  });

  it("E6: a submit refused with 400 lists the files the same way", async () => {
    stubBackend({ ok: false, status: 400, body: {
      ok: false, error_code: "INVALID_DAG", message: "[INPUT_EMPTY] /data/x.raw 为空",
      bad_files: badFiles, ok_files: ["/data/db.fasta"], resubmit_without_bad_files: true,
    } });
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    const panel = await screen.findByTestId("wb-refusal-files");
    expect(panel).toHaveTextContent("其余文件已通过检查，去掉上面列出的文件后可以重新提交。");
  });

  it("E6: a refusal with no named files keeps the toast and shows no list", async () => {
    stubBackend({ ok: true }, {}, 202, {
      preflight: {
        valid: false,
        errors: [{ severity: "error", code: "DISK_LOW", field: "output", message: "剩余 1 GB" }],
        warnings: [], execution_plan: { requires_confirmation: false, implicit_dependencies: [] },
      },
    });
    const { toast } = await import("sonner");
    vi.mocked(toast.error).mockClear();
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(vi.mocked(toast.error)).toHaveBeenCalled());
    expect(screen.queryByTestId("wb-refusal-files")).toBeNull();
  });

  it("E6: the list goes away when dismissed, and when the next run starts", async () => {
    const extra: { preflight?: unknown } = {
      preflight: preflightWithFiles([
        { severity: "error", code: "INPUT_EMPTY", field: "raw_paths", message: "/data/x.raw 为空" },
      ]),
    };
    stubBackend({ ok: true }, {}, 202, extra);
    render(<WorkbenchPanel threadId="t1" />);
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await screen.findByTestId("wb-refusal-files");
    fireEvent.click(screen.getByTestId("wb-refusal-dismiss"));
    expect(screen.queryByTestId("wb-refusal-files")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await screen.findByTestId("wb-refusal-files");
    // The next run is fine: the old list must not stay on screen beside it.
    extra.preflight = undefined;
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(screen.queryByTestId("wb-refusal-files")).toBeNull());
  });
});
