// P5-C0: the front-end half of the contract. Every fixture the backend's golden test
// pinned is (1) valid against its schema, and (2) read by the REAL client code without
// dropping a field or throwing. A field renamed in the backend turns the golden test red;
// a field renamed in the client turns the assertions below red.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchGraphDoc, saveGraphDoc, type GraphDocV3 } from "@/lib/graph-doc";
import { fetchDecision } from "@/lib/run-decision";
import { fetchNodeOutputPreview } from "@/lib/node-output";
import { unfinishedGroups } from "@/lib/cancel-run";
import { fetchToolRegistry, loadRegistry, getSnapshot, resetToolRegistry } from "@/lib/tool-registry/registry";
import { RunsSection } from "@/components/thread/panels/workbench/inspector/RunsSection";
import { LogView } from "@/components/thread/panels/bottom-up/plugins/inspectorTabs";
import { BACKEND, GENERATED, answer, dirHash, fixtures, only, validate } from "./load";

beforeEach(() => vi.unstubAllGlobals());
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); });

describe("the synced copy", () => {
  it("is the backend directory, file for file", () => {
    expect(dirHash(GENERATED)).toBe(dirHash(BACKEND));
  });
});

describe("every fixture", () => {
  it("has some", () => expect(fixtures().length).toBeGreaterThan(15));
  it.each(fixtures().map((f) => [f.id, f] as const))("%s is valid against its schema", (_id, f) => {
    expect(validate(f.schema, f.response)).toEqual([]);
  });
});

describe("GET /graph-docs", () => {
  it.each([...only("graph-docs").filter((f) => f.request?.method === "GET"), ...only("graph-docs", true)].map(
    (f) => [f.id, f] as const,
  ))("%s: the client keeps the document and the version", async (_id, f) => {
    vi.stubGlobal("fetch", vi.fn(answer(f)));
    const got = await fetchGraphDoc("t-g");
    expect(got.failed).toBeUndefined();
    expect(got.doc).toEqual(f.response.doc);
    expect(got.version).toBe(f.response.version ?? 0);
    expect(typeof got.version).toBe("number");        // the next write is based on it: a string would send "1"
  });
});

describe("PUT /graph-docs", () => {
  const doc = only("graph-docs").find((f) => f.id.endsWith("get-v3"))!.response.doc as GraphDocV3;
  it.each(only("graph-docs").filter((f) => f.request?.method === "PUT").map((f) => [f.id, f] as const))(
    "%s: the request the client builds is allowed, the answer is read",
    async (_id, f) => {
      const stub = vi.fn(answer(f));
      vi.stubGlobal("fetch", stub);
      const got = await saveGraphDoc("t-g", doc, 0);
      const sent = JSON.parse((stub.mock.calls[0] as unknown as [string, RequestInit])[1].body as string);
      expect(validate("graph-docs-put-request.json", sent)).toEqual([]);
      expect(got.status).toBe(f.status);
      if (f.status === 200) {
        expect(got).toMatchObject({ ok: true, version: f.response.version, updated_at: f.response.updated_at });
        expect(typeof got.version).toBe("number");
      } else if (f.status === 409) {
        expect(got).toMatchObject({ ok: false, version: f.response.version });
        expect(got.doc).toEqual(f.response.doc);
      } else {
        expect(got.ok).toBe(false);
      }
    },
  );
});

describe("GET /dag-tab-runs", () => {
  it.each(only("dag-tab-runs").map((f) => [f.id, f] as const))("%s: unfinished runs are found by id", (_id, f) => {
    const want = f.response.runs.filter((r: { finished_at: string | null }) => !r.finished_at).map(
      (r: { job_group_id: string }) => r.job_group_id,
    );
    expect(want.length).toBeGreaterThan(0);
    expect(unfinishedGroups(f.response.runs)).toEqual(want);
    expect(f.response.runs[0].run_id).toEqual(expect.any(String));
  });
});

describe("GET /dag-tab-runs/steps/{step}", () => {
  it.each([...only("dag-tab-runs-steps"), ...only("dag-tab-runs-steps", true)].map((f) => [f.id, f] as const))(
    "%s: the history shows one row per run, newest first",
    async (_id, f) => {
      vi.stubGlobal("fetch", vi.fn(answer(f)));
      const onPin = vi.fn();
      render(<RunsSection threadId="t-c" tabId="tab-c" panel="bottom-up" stepId="convert[A]" pinnedNodeId={null} onPin={onPin} />);
      const ids = [...f.response.runs]
        .sort((a, b) => (b.submitted_at ?? "").localeCompare(a.submitted_at ?? ""))
        .map((r: { node_id: string }) => r.node_id);
      await waitFor(() => expect(screen.getAllByTestId(/^run-row-/)).toHaveLength(ids.length));
      expect(screen.getAllByTestId(/^run-row-/).map((e) => e.getAttribute("data-testid"))).toEqual(
        ids.map((i: string) => `run-row-${i}`),
      );
      for (const run of f.response.runs) {
        const row = screen.getByTestId(`run-row-${run.node_id}`);
        expect(row).toHaveTextContent(run.status === "FAILED" ? "失败" : "已完成");
        expect(row.querySelector(".nd-run__dur")?.textContent).toBe(
          run.duration_seconds == null ? "—" : "13 秒",
        );
        expect(row.querySelector(".nd-run__when")?.textContent).toContain("05-18");
        fireEvent.click(screen.getByTestId(`run-pin-${run.node_id}`));
        expect(onPin).toHaveBeenLastCalledWith(run);
      }
      // the page's next_cursor alone decides whether "load more" shows (shards=all pages)
      expect(screen.queryByRole("button", { name: "加载更多" }) !== null).toBe(
        typeof f.response.next_cursor === "string",
      );
    },
  );
});

describe("GET /log-content", () => {
  it("uses the returned byte offset for the next page and stops on done without terminal status", async () => {
    vi.useFakeTimers();
    const f = only("log-content").find((f) => f.id === "log-content/tail")!;
    const offsets: string[] = [];
    const tokens: (string | null)[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://localhost");
      if (url.pathname === "/api/nodes") {
        return new Response(JSON.stringify({ nodes: [{ output_dir: "/ws/run", status: "RUNNING" }] }));
      }
      offsets.push(url.searchParams.get("offset")!);
      tokens.push(url.searchParams.get("file_token"));
      // First page uses the frozen bytes but represents a log still being written.
      return answer({ ...f, response: { ...f.response, done: offsets.length > 1 } })();
    }));
    await act(async () => { render(<LogView nodeId="n-1" tool="msconvert" />); });
    expect(offsets).toEqual(["0"]);
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(offsets).toEqual(["0", String(f.response.offset)]);
    expect(f.response.file_token).toEqual(expect.any(String));
    expect(tokens).toEqual([null, f.response.file_token]);
    await act(async () => { await vi.advanceTimersByTimeAsync(10000); });
    expect(offsets).toHaveLength(2);
  });
  it.each([false, true])("clears old lines on reset (retry from zero: %s)", async (retry) => {
    vi.useFakeTimers();
    const tail = only("log-content").find((f) => f.id === "log-content/tail")!;
    const reset = only("log-content").find((f) => f.id === "log-content/reset")!;
    expect(reset.response.reset).toBe(true);
    const requests: URL[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://localhost");
      if (url.pathname === "/api/nodes") {
        return new Response(JSON.stringify({ nodes: [{ output_dir: "/ws/run", status: "RUNNING" }] }));
      }
      requests.push(url);
      if (requests.length === 1) return answer({ ...tail, response: { ...tail.response, lines: ["old generation"], done: false } })();
      if (requests.length === 2) {
        const response = { ...reset.response, done: false };
        if (retry) { response.lines = []; response.offset = 0; delete response.file_token; }
        return answer({ ...reset, response })();
      }
      return answer({ ...tail, response: { ...tail.response, done: true } })();
    }));
    await act(async () => { render(<LogView nodeId="n-1" tool="msconvert" />); });
    expect(screen.getByTestId("log-pre")).toHaveTextContent("old generation");
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(screen.getByTestId("log-pre")).not.toHaveTextContent("old generation");
    if (!retry) expect(screen.getByTestId("log-pre")).toHaveTextContent(reset.response.lines[0]);
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(requests[2].searchParams.get("offset")).toBe(retry ? "0" : String(reset.response.offset));
    expect(requests[2].searchParams.get("file_token")).toBe(retry ? null : reset.response.file_token);
    expect(screen.getByTestId("log-pre")).toHaveTextContent(tail.response.lines[0]);
  });
  it.each(only("log-content").map((f) => [f.id, f] as const))("%s: the lines reach the log view", async (_id, f) => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) =>
        String(input).startsWith("/api/nodes")
          ? new Response(JSON.stringify({ nodes: [{ output_dir: "/ws/run", status: "COMPLETED" }] }), { status: 200 })
          : answer(f)(),
      ),
    );
    render(<LogView nodeId="n-1" tool="msconvert" />);
    if (f.response.lines.length === 0) {
      await waitFor(() => expect(screen.getByTestId("log-pre")).toBeTruthy());
      expect(screen.getByTestId("log-pre").textContent).not.toContain("line one");
      return;
    }
    await waitFor(() => expect(screen.getByTestId("log-pre").textContent).toContain(f.response.lines[0]));
    for (const line of f.response.lines) expect(screen.getByTestId("log-pre").textContent).toContain(line);
  });
});

describe("GET /node-output", () => {
  it.each(only("node-output").map((f) => [f.id, f] as const))("%s: the preview or the refusal's reason is kept", async (_id, f) => {
    vi.stubGlobal("fetch", vi.fn(answer(f)));
    const got = await fetchNodeOutputPreview("n-o", "/x", 2);
    if (f.status === 200) {
      expect(got).toEqual(f.response);
    } else {
      expect(got).toMatchObject({ ok: false, status: f.status });
      expect((got as { error: string }).error).toBe(f.response.error ?? f.response.detail);
    }
  });
});

describe("GET /api/tools", () => {
  it("rejects deletion of verified, while allowing additive fields", () => {
    const f = only("api-tools")[0];
    const body = structuredClone(f.response);
    body.tools[0].future_field = true;
    expect(validate(f.schema, body)).toEqual([]);
    delete body.tools[0].verified;
    expect(validate(f.schema, body).join(" ")).toContain("verified");
  });
  it.each(only("api-tools").map((f) => [f.id, f] as const))("%s: the registry keeps the revision and every row", async (_id, f) => {
    resetToolRegistry();
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => (String(input) === "/api/api/tools" ? answer(f)() : new Response("{}", { status: 404 }))));
    const body = await fetchToolRegistry(null);
    expect(body.rev).toBe(f.response.rev);
    expect(body.tools).toEqual(f.response.tools);
    await loadRegistry(null);
    const snap = getSnapshot();
    expect(snap.rev).toBe(f.response.rev);
    expect(Object.keys(snap.byName).sort()).toEqual(f.response.tools.map((t: { name: string }) => t.name).sort());
    expect(snap.byName.msconvert.origin).toBe("builtin");
  });
});

describe("GET /dag/runs/{group}/decision", () => {
  it.each(only("run-decision").map((f) => [f.id, f] as const))("%s: the view carries the answer", async (_id, f) => {
    vi.stubGlobal("fetch", vi.fn(answer(f)));
    const got = await fetchDecision("g");
    expect(got).not.toBeNull();
    expect(got!.state).toBe(f.response.state);
    expect(got!.pass).toBe(f.response.pass);
    expect(got!.history).toHaveLength(f.response.history.length);
    expect(got!.samples).toEqual(f.response.samples);
    if (f.response.offered === null) expect(got!.offered).toBeNull();
    else {
      expect(got!.offered!.failed).toEqual(f.response.offered.failed);
      expect(got!.offered!.skipped_steps).toEqual(f.response.offered.skipped_steps);
      expect(got!.offered!.options).toEqual(f.response.offered.options);
    }
  });
});
