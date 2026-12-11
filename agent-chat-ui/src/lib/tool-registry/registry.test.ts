import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  deleteToolPack,
  inspectToolPack,
  isToolEnabled,
  noteRev,
  registerToolPack,
  registryCache,
  resetToolRegistry,
  schemaCache,
  setToolEnabled,
  type RegistryTool,
} from "./registry";
import { useEnsureToolRegistry, useToolRegistry } from "./useToolRegistry";

function tool(name: string, extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name,
    label: name.toUpperCase(),
    summary: "",
    family: ["bottom-up", "database"],
    version: "1",
    origin: "builtin",
    available: true,
    unavailable_reason: null,
    multi_parent: "single",
    inputs: [],
    outputs: [],
    ...extra,
  };
}

function ok(body: unknown): Response {
  return { ok: true, status: 200, json: async () => body } as Response;
}

const isList = (url: string) => /\/api\/tools(\?|$)/.test(url);

function backend(state: { rev: string; tools: RegistryTool[] }) {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (isList(url)) return ok({ rev: state.rev, tools: state.tools, invalid: [] });
    const name = decodeURIComponent(url.split("/api/tools/")[1].split("?")[0]);
    const t = state.tools.find((x) => x.name === name)!;
    return ok({ ...t, params_schema: { properties: {} }, core_params: [] });
  });
}

const listCalls = (f: ReturnType<typeof vi.fn>) =>
  f.mock.calls.filter(([u]) => isList(String(u))).length;

describe("tool registry", () => {
  beforeEach(() => resetToolRegistry());
  afterEach(() => vi.unstubAllGlobals());

  it("fetches once per thread and prefetches every tool's detail", async () => {
    const f = backend({ rev: "r1", tools: [tool("msconvert"), tool("ws-demo")] });
    vi.stubGlobal("fetch", f);

    const a = renderHook(() => useToolRegistry("t1"));
    await waitFor(() => expect(a.result.current.tools).toHaveLength(2));
    expect(f).toHaveBeenCalledWith("/api/api/tools?thread_id=t1", { cache: "no-store" });
    expect(a.result.current.byName["ws-demo"].label).toBe("WS-DEMO");
    expect(a.result.current.rev).toBe("r1");

    const b = renderHook(() => useToolRegistry("t1"));
    expect(b.result.current.tools).toHaveLength(2);
    await waitFor(() => expect(schemaCache.size).toBe(2));
    expect(listCalls(f)).toBe(1);
    expect(f).toHaveBeenCalledWith("/api/api/tools/ws-demo?thread_id=t1", { cache: "no-store" });
  });

  it("refetches when the polled rev differs from the cached one", async () => {
    const state = { rev: "r1", tools: [tool("msconvert")] };
    const f = backend(state);
    vi.stubGlobal("fetch", f);
    const { result } = renderHook(() => useToolRegistry("t1"));
    await waitFor(() => expect(result.current.rev).toBe("r1"));

    act(() => noteRev("r1"));
    expect(listCalls(f)).toBe(1);

    state.rev = "r2";
    state.tools = [tool("msconvert"), tool("ws-demo")];
    act(() => noteRev("r2"));
    await waitFor(() => expect(result.current.rev).toBe("r2"));
    expect(result.current.tools.map((t) => t.name)).toEqual(["msconvert", "ws-demo"]);
    expect(registryCache.byName["ws-demo"]).toBeDefined();
    expect(listCalls(f)).toBe(2);
  });

  it("a failed request leaves tools empty with an error, and never throws", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("offline"); }));
    const { result } = renderHook(() => useToolRegistry("t1"));
    await waitFor(() => expect(result.current.error).toBeTruthy());
    expect(result.current.tools).toEqual([]);
    expect(result.current.loading).toBe(false);
    expect(schemaCache.size).toBe(0);

    resetToolRegistry();
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 500 }) as Response));
    const again = renderHook(() => useToolRegistry("t1"));
    await waitFor(() => expect(again.result.current.error).toBeTruthy());
    expect(again.result.current.tools).toEqual([]);
  });

  it("prefetches details at most six at a time", async () => {
    const tools = Array.from({ length: 10 }, (_, i) => tool(`t${i}`));
    let inFlight = 0;
    let peak = 0;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (isList(url)) return ok({ rev: "r1", tools, invalid: [] });
      inFlight += 1;
      peak = Math.max(peak, inFlight);
      await new Promise((r) => setTimeout(r, 5));
      inFlight -= 1;
      return ok({ ...tools[0], params_schema: {}, core_params: [] });
    }));
    renderHook(() => useToolRegistry("t1"));
    await waitFor(() => expect(schemaCache.size).toBe(10));
    expect(peak).toBeLessThanOrEqual(6);
    expect(peak).toBeGreaterThan(1);
  });
});

function reply(status: number, body?: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => {
      if (body === undefined) throw new SyntaxError("Unexpected end of JSON input");
      return body;
    },
  } as Response;
}

/** The list/detail backend above, plus scripted answers for the management
 *  endpoints keyed by `METHOD path`. */
function managed(
  state: { rev: string; tools: RegistryTool[] },
  answers: Record<string, () => Response>,
) {
  const list = backend(state);
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const key = `${init?.method ?? "GET"} ${url}`;
    if (answers[key]) return answers[key]();
    return list(input);
  });
}

describe("tool management API", () => {
  beforeEach(() => resetToolRegistry());
  afterEach(() => vi.unstubAllGlobals());

  it("treats a tool without `enabled` (older backend) as enabled", () => {
    expect(isToolEnabled(tool("a"))).toBe(true);
    expect(isToolEnabled(tool("a", { enabled: true }))).toBe(true);
    expect(isToolEnabled(tool("a", { enabled: false }))).toBe(false);
  });

  it("setToolEnabled PUTs the flag, then reloads the registry before resolving", async () => {
    const state = { rev: "r1", tools: [tool("msbooster")] };
    const f = managed(state, {
      "PUT /api/api/tools/msbooster/enabled": () => {
        state.rev = "r2";
        state.tools = [tool("msbooster", { enabled: false })];
        return reply(200, { name: "msbooster", enabled: false, rev: "r2" });
      },
    });
    vi.stubGlobal("fetch", f);
    const { result } = renderHook(() => useToolRegistry("t1"));
    await waitFor(() => expect(result.current.rev).toBe("r1"));

    await act(() => setToolEnabled("msbooster", false));

    expect(f).toHaveBeenCalledWith("/api/api/tools/msbooster/enabled", {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ enabled: false }),
    });
    expect(result.current.rev).toBe("r2");
    expect(result.current.byName.msbooster.enabled).toBe(false);
    expect(listCalls(f)).toBe(2);
  });

  it("setToolEnabled rejects with the backend's reason and does not reload", async () => {
    const state = { rev: "r1", tools: [tool("ws-demo", { origin: "workspace" })] };
    const f = managed(state, {
      "PUT /api/api/tools/ws-demo/enabled": () =>
        reply(400, { detail: "对话工作区里的工具不在全局管理范围" }),
    });
    vi.stubGlobal("fetch", f);
    const { result } = renderHook(() => useToolRegistry("t1"));
    await waitFor(() => expect(result.current.rev).toBe("r1"));

    await expect(setToolEnabled("ws-demo", false)).rejects.toThrow(
      "对话工作区里的工具不在全局管理范围",
    );
    expect(listCalls(f)).toBe(1);
  });

  it("inspectToolPack POSTs the folder and returns the report as-is", async () => {
    const report = {
      ok: false, errors: ["含 hooks.py"], name: "my-deconv", label: "My Deconv",
      version: "0.1", summary: "", family: ["deconvolution"], params_count: 3,
      inputs: [], outputs: [], availability: { available: true, reasons: [] },
      has_example: false, size_bytes: 10,
    };
    const f = managed({ rev: "r1", tools: [] }, {
      "POST /api/api/tools/packs/inspect": () => reply(200, report),
    });
    vi.stubGlobal("fetch", f);

    await expect(inspectToolPack("/data/my-deconv")).resolves.toEqual(report);
    expect(f).toHaveBeenCalledWith("/api/api/tools/packs/inspect", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ path: "/data/my-deconv" }),
    });
  });

  it("registerToolPack hands back the backend's reasons for 400 / 409 / 422", async () => {
    const answers: Record<number, Response> = {
      400: reply(400, { errors: ["含 hooks.py", "含符号链接"] }),
      409: reply(409, { detail: "与已有工具 toppic 重名" }),
      422: reply(422, { smoke: { ok: false, reasons: ["示例输出缺少 *.tsv"] } }),
    };
    let status = 400;
    const f = managed({ rev: "r1", tools: [] }, {
      "POST /api/api/tools/packs": () => answers[status],
    });
    vi.stubGlobal("fetch", f);

    await expect(registerToolPack("/p", true)).resolves.toEqual({
      ok: false, status: 400, reasons: ["含 hooks.py", "含符号链接"],
    });
    expect(f).toHaveBeenCalledWith("/api/api/tools/packs", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ path: "/p", smoke: true }),
    });
    status = 409;
    await expect(registerToolPack("/p", false)).resolves.toEqual({
      ok: false, status: 409, reasons: ["与已有工具 toppic 重名"],
    });
    status = 422;
    await expect(registerToolPack("/p", true)).resolves.toEqual({
      ok: false, status: 422, reasons: ["示例输出缺少 *.tsv"],
    });
  });

  it("registerToolPack 201 and deleteToolPack 204 both reload the registry", async () => {
    const state = { rev: "r1", tools: [tool("msconvert")] };
    const mine = tool("my-deconv", { origin: "user" });
    const smoke = { ran: true, ok: true, reasons: [] };
    const f = managed(state, {
      "POST /api/api/tools/packs": () => {
        state.rev = "r2";
        state.tools = [tool("msconvert"), mine];
        return reply(201, { tool: mine, smoke });
      },
      "DELETE /api/api/tools/packs/my-deconv": () => {
        state.rev = "r3";
        state.tools = [tool("msconvert")];
        return reply(204); // no body: parsing one would throw
      },
    });
    vi.stubGlobal("fetch", f);
    const { result } = renderHook(() => useToolRegistry("t1"));
    await waitFor(() => expect(result.current.rev).toBe("r1"));

    let registered: Awaited<ReturnType<typeof registerToolPack>> | undefined;
    await act(async () => {
      registered = await registerToolPack("/data/my-deconv", true);
    });
    expect(registered).toEqual({ ok: true, tool: mine, smoke });
    expect(result.current.byName["my-deconv"]).toBeDefined();

    await act(() => deleteToolPack("my-deconv"));
    expect(f).toHaveBeenCalledWith("/api/api/tools/packs/my-deconv", { method: "DELETE" });
    expect(result.current.byName["my-deconv"]).toBeUndefined();
    expect(listCalls(f)).toBe(3);
  });

  it("deleteToolPack rejects with the backend's reason", async () => {
    vi.stubGlobal("fetch", managed({ rev: "r1", tools: [] }, {
      "DELETE /api/api/tools/packs/toppic": () =>
        reply(400, { detail: "内置工具只能停用，不能删除" }),
    }));
    await expect(deleteToolPack("toppic")).rejects.toThrow("内置工具只能停用，不能删除");
  });

  it("useEnsureToolRegistry loads /api/tools on web even when workbench is not mounted", async () => {
    const f = managed({ rev: "r1", tools: [tool("msconvert", { label: "MSConvert" })] }, {});
    vi.stubGlobal("fetch", f);
    renderHook(() => useEnsureToolRegistry("t1"));
    await waitFor(() => expect(registryCache.byName.msconvert?.label).toBe("MSConvert"));
    expect(listCalls(f)).toBe(1);
  });
});
