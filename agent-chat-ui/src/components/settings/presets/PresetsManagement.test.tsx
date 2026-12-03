// Tests for Settings -> Presets & templates: list, scope and evidence display, stale warning,
// enable/disable and confirmed deletion with an explicit scope.
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PresetsManagement } from "./PresetsManagement";

const EVIDENCE = {
  source: "autosearch",
  run_id: "as-run-1",
  thread_id: "t0",
  verified_at: "2026-09-10T10:00:00Z",
  validation: "holdout",
  metrics: [
    { id: "proteoform_pass_count", value: 1420, constraint: { fdr: 0.01, level: "proteoform" } },
  ],
  heldout_paired: { gained: 48, lost: 9, p_gain: 0.0002 },
};

const TUNED = {
  schema_version: 2, kind: "param_preset", id: "tuned", scope: "workspace", label: "TopPIC 调优",
  description: "留出验证通过", enabled: true, created_at: "2026-09-10T10:00:00Z",
  updated_at: "2026-09-10T10:00:00Z", issued_by: "user", evidence: EVIDENCE,
  tool_schema_fingerprints: { toppic: "abc" }, tool_configs: { toppic: { num_shift: 1 } },
  stale: false, stale_reason: null,
};

const FLOW = {
  ...TUNED, kind: "workflow_template", id: "flow", label: "闭式流程", scope: "global",
  tool_configs: undefined, stale: true, stale_reason: "toppic 参数 foo 已不被识别",
  evidence: {
    ...EVIDENCE, source: "workflow_run", validation: "workflow_completed", heldout_paired: undefined,
    metrics: [{ id: "psm", value: 9000, constraint: null }],
  },
};

const OFF = { ...TUNED, id: "same", scope: "workspace", label: "同名工作区", enabled: false };
const SAME_GLOBAL = { ...TUNED, id: "same", scope: "global", label: "同名全局" };

type Call = { url: string; method: string; body: unknown };

function stub(rows: unknown[]) {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      calls.push({ url, method, body: init?.body ? JSON.parse(String(init.body)) : null });
      if (method === "GET") return { ok: true, status: 200, json: async () => ({ presets: rows }) } as Response;
      return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
    }),
  );
  return calls;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("设置 → 预设与模板", () => {
  it("lists both scopes with kind, scope and the evidence summary", async () => {
    const calls = stub([TUNED, FLOW]);
    render(<PresetsManagement threadId="t1" />);

    const tuned = await screen.findByTestId("preset-row-workspace-tuned");
    expect(calls[0].url).toBe("/api/presets?thread_id=t1");
    expect(tuned).toHaveTextContent("TopPIC 调优");
    expect(within(tuned).getByText("本工作区")).toBeInTheDocument();
    expect(within(tuned).getByText("参数预设")).toBeInTheDocument();
    expect(tuned).toHaveTextContent("as-run-1");
    expect(tuned).toHaveTextContent("1% FDR");
    expect(within(tuned).queryByTestId("preset-unconstrained-workspace-tuned")).toBeNull();

    const flow = screen.getByTestId("preset-row-global-flow");
    expect(within(flow).getByText("全局")).toBeInTheDocument();
    expect(within(flow).getByText("流程模板")).toBeInTheDocument();
  });

  it("marks an unconstrained metric and a stale preset visibly, with the reason", async () => {
    stub([TUNED, FLOW]);
    render(<PresetsManagement threadId="t1" />);
    const flow = await screen.findByTestId("preset-row-global-flow");

    expect(within(flow).getByTestId("preset-unconstrained-global-flow")).toHaveTextContent("无约束口径");
    const stale = within(flow).getByTestId("preset-stale-global-flow");
    expect(stale).toHaveTextContent("已过期");
    expect(stale).toHaveTextContent("toppic 参数 foo 已不被识别");
    expect(screen.queryByTestId("preset-stale-workspace-tuned")).toBeNull();
  });

  it("toggles enabled through PATCH with the scope in the path and thread_id in the query", async () => {
    const calls = stub([TUNED]);
    render(<PresetsManagement threadId="t1" />);
    const toggle = await screen.findByTestId("preset-toggle-workspace-tuned");
    expect(toggle).toHaveAttribute("aria-checked", "true");
    fireEvent.click(toggle);

    await waitFor(() => expect(calls.some((c) => c.method === "PATCH")).toBe(true));
    const patch = calls.find((c) => c.method === "PATCH")!;
    expect(patch.url).toBe("/api/presets/workspace/tuned?thread_id=t1");
    expect(patch.body).toEqual({ enabled: false });
  });

  it("asks before deleting, and a cancel sends nothing", async () => {
    const calls = stub([TUNED]);
    render(<PresetsManagement threadId="t1" />);
    fireEvent.click(await screen.findByTestId("preset-delete-workspace-tuned"));

    expect(await screen.findByTestId("preset-delete-dialog")).toBeInTheDocument();
    expect(calls.filter((c) => c.method === "DELETE")).toEqual([]);
    fireEvent.click(screen.getByTestId("preset-delete-cancel"));
    await waitFor(() => expect(screen.queryByTestId("preset-delete-dialog")).toBeNull());
    expect(calls.filter((c) => c.method === "DELETE")).toEqual([]);
  });

  it("deletes only the scope of the clicked row when an id exists in both scopes", async () => {
    const calls = stub([OFF, SAME_GLOBAL]);
    render(<PresetsManagement threadId="t1" />);
    fireEvent.click(await screen.findByTestId("preset-delete-workspace-same"));
    fireEvent.click(await screen.findByTestId("preset-delete-confirm"));

    await waitFor(() => expect(calls.some((c) => c.method === "DELETE")).toBe(true));
    const deletes = calls.filter((c) => c.method === "DELETE");
    expect(deletes).toHaveLength(1);
    expect(deletes[0].url).toBe("/api/presets/workspace/same?thread_id=t1");
    // The list is read again afterwards.
    await waitFor(() => expect(calls.filter((c) => c.method === "GET").length).toBeGreaterThan(1));
  });

  it("shows a disabled preset as off and says when nothing is saved", async () => {
    stub([OFF]);
    const { unmount } = render(<PresetsManagement threadId="t1" />);
    const row = await screen.findByTestId("preset-row-workspace-same");
    expect(within(row).getByTestId("preset-toggle-workspace-same")).toHaveAttribute("aria-checked", "false");
    unmount();

    stub([]);
    render(<PresetsManagement threadId="t1" />);
    expect(await screen.findByTestId("presets-empty")).toBeInTheDocument();
  });

  it("reads without a thread id and says workspace presets are unavailable", async () => {
    const calls = stub([FLOW]);
    render(<PresetsManagement threadId={null} />);
    await screen.findByTestId("preset-row-global-flow");
    expect(calls[0].url).toBe("/api/presets");
    expect(screen.getByTestId("presets-workspace-unavailable")).toBeInTheDocument();
  });
});
