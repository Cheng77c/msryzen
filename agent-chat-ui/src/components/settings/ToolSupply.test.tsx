// 设置 → 工具管理的供给部分（P2-E E3）：七种状态、在用程序、指定路径、重新检测、
// 许可证确认、告警。后端按 P2-API 合入后的形状桩。
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { ToolManagement } from "./ToolManagement";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

function tool(name: string, extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: name, summary: "", family: ["bottom-up", "search-engine"],
    version: "1.0", origin: "builtin", enabled: true, available: true,
    unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
    state: "ok", source: "bundled",
    supply: { path: `/opt/${name}/${name}.exe`, version: "2.0", version_source: "file", license: null },
    configured_path: null,
    ...extra,
  };
}

const lic = (o: Record<string, unknown> = {}) => ({
  required: true, confirmed: false, expires: null, problem: null, ...o,
});

const TOOLS: RegistryTool[] = [
  tool("sage"),
  tool("msfragger", {
    label: "MSFragger", available: false, state: "missing", source: "missing",
    unavailable_reason: "本机未找到该工具", supply: { path: null, version: null, version_source: null, license: null },
  }),
  tool("toppic", { source: "configured", configured_path: "/x/toppic" }),
  tool("ionquant", {
    source: "installed", supply: { path: "C:/q/IonQuant.jar", version: "1.10", version_source: "file", license: lic() },
  }),
  tool("diatracer", { source: "bundled", supply: { path: "C:/b/d.jar", version: "1", version_source: "file", license: lic({ required: false }) } }),
  tool("winonly", { available: false, state: "unconfirmed", source: "installed", unavailable_reason: "程序已找到，尚未确认" }),
  tool("broke", { available: false, state: "broken", source: "broken", unavailable_reason: "缺少 Java" }),
  tool("scanning", { available: false, state: "unverified", source: "missing", verified: false, unavailable_reason: "无法确认" }),
  tool("off", { enabled: false, state: "disabled", source: "disabled" }),
  tool("noted", { config_note: "配置文件 /etc/t.toml 未能使用，已改用内置默认配置" }),
];

const reply = (status: number, body?: unknown): Response =>
  ({ ok: status >= 200 && status < 300, status, json: async () => body }) as Response;

type Opts = {
  tools?: RegistryTool[];
  warnings?: string[];
  config_warnings?: unknown[];
  scan?: { complete: boolean; detect_only?: unknown[] } | null;
  putPath?: (name: string, body: { path: string }) => Response | Promise<Response>;
  redetect?: () => Response | Promise<Response>;
  /** Answers the machine-scan question; `undefined` falls back to the default answer. */
  scanState?: () => Response | Promise<Response> | undefined;
};

function stubBackend(o: Opts = {}) {
  const st = { n: 1, scan: o.scan === undefined ? { complete: true, detect_only: [] } : o.scan, tools: o.tools ?? TOOLS };
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (/\/api\/tools\/supply\/state/.test(url)) {
      const custom = o.scanState?.();
      if (custom) return custom;
      return st.scan === null ? reply(404, {}) : reply(200, {
        generation: st.n, detected: true, seconds: 1, taken_at: "t", warnings: [],
        detect_only: [], ...st.scan,
      });
    }
    if (/\/api\/tools\/redetect/.test(url) && method === "POST") {
      st.n += 1;
      return o.redetect ? o.redetect() : reply(200, { rev: `r${st.n}`, complete: true, seconds: 1, found: 3, warnings: [] });
    }
    const path = /\/api\/tools\/([^/?]+)\/path/.exec(url);
    if (path && method === "PUT") {
      const body = JSON.parse(String(init!.body));
      if (o.putPath) return o.putPath(decodeURIComponent(path[1]), body);
      st.n += 1;
      return reply(200, { name: path[1], rev: `r${st.n}`, source: "configured", path: body.path });
    }
    if (path && method === "DELETE") { st.n += 1; return reply(200, { name: path[1], rev: `r${st.n}` }); }
    const l = /\/api\/tools\/([^/?]+)\/license/.exec(url);
    if (l && method === "PUT") { st.n += 1; return reply(200, { name: l[1], rev: `r${st.n}` }); }
    if (/\/api\/tools(\?|$)/.test(url)) {
      return reply(200, {
        rev: `r${st.n}`, tools: st.tools, invalid: [],
        warnings: o.warnings ?? [], config_warnings: o.config_warnings ?? [],
      });
    }
    return reply(404, {});
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, st };
}

const row = (n: string) => screen.getByTestId(`tool-row-${n}`);
const pill = (n: string) => row(n).querySelector<HTMLElement>("[data-status]");
const calls = (f: ReturnType<typeof vi.fn>, re: RegExp, method?: string) =>
  f.mock.calls.filter(([u, i]) => re.test(String(u)) && (!method || (i as RequestInit | undefined)?.method === method));

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("ToolManagement supply (E3)", () => {
  it("says each of the seven states in its own words", async () => {
    stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-sage");
    expect([pill("sage")!.dataset.status, pill("sage")!.textContent]).toEqual(["available", "可用"]);
    expect([pill("msfragger")!.dataset.status, pill("msfragger")!.textContent]).toEqual(["missing", "缺失"]);
    expect([pill("broke")!.dataset.status, pill("broke")!.textContent]).toEqual(["unavailable", "环境不可用"]);
    expect([pill("scanning")!.dataset.status, pill("scanning")!.textContent]).toEqual(["unverified", "依赖未确认"]);
    expect([pill("winonly")!.dataset.status, pill("winonly")!.textContent]).toEqual(["unconfirmed", "需要确认"]);
    expect([pill("off")!.dataset.status, pill("off")!.textContent]).toEqual(["disabled", "已停用"]);
    expect(row("broke").textContent).toContain("缺少 Java");
  });

  it("while the machine scan has not finished, unknown is said to be unfinished, not missing", async () => {
    stubBackend({ scan: { complete: false } });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-scanning");
    await waitFor(() => expect(pill("scanning")!.textContent).toBe("检测未完成"));
    expect(pill("scanning")!.dataset.status).toBe("scanning");
    expect(pill("msfragger")!.textContent).toBe("缺失");
  });

  it("names where a working program comes from", async () => {
    stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-sage");
    expect(within(row("sage")).getByTestId("tool-source-sage")).toHaveTextContent("随包");
    expect(within(row("toppic")).getByTestId("tool-source-toppic")).toHaveTextContent("已指定路径");
    expect(within(row("ionquant")).getByTestId("tool-source-ionquant")).toHaveTextContent("已检测到");
    expect(within(row("msfragger")).queryByTestId("tool-source-msfragger")).toBeNull();
  });

  it("shows the program in use and its version; shows none where the backend gives no path", async () => {
    stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-sage");
    expect(within(row("sage")).getByTestId("tool-path-sage")).toHaveTextContent("/opt/sage/sage.exe");
    expect(within(row("sage")).getByTestId("tool-path-sage")).toHaveTextContent("2.0");
    expect(within(row("msfragger")).queryByTestId("tool-path-msfragger")).toBeNull();
  });

  it("points a tool at a program: PUT, then the table is read again", async () => {
    const { fetchMock } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-msfragger");
    const lists = () => calls(fetchMock, /\/api\/tools(\?|$)/, undefined).length;
    const before = lists();
    fireEvent.click(within(row("msfragger")).getByRole("button", { name: "指定路径" }));
    fireEvent.change(await screen.findByTestId("supply-path-input"), { target: { value: "D:\\tools\\MSFragger.jar" } });
    fireEvent.click(screen.getByTestId("supply-path-save"));
    await waitFor(() => expect(calls(fetchMock, /\/path/, "PUT")).toHaveLength(1));
    expect(JSON.parse(String((calls(fetchMock, /\/path/, "PUT")[0][1] as RequestInit).body))).toEqual({ path: "D:\\tools\\MSFragger.jar" });
    expect(String(calls(fetchMock, /\/path/, "PUT")[0][0])).toContain("thread_id=t1");
    await waitFor(() => expect(lists()).toBeGreaterThan(before));
    await waitFor(() => expect(screen.queryByTestId("supply-path-input")).toBeNull());
  });

  it("a refused path stays in the dialog with the reason, and nothing is saved or reloaded", async () => {
    const { fetchMock } = stubBackend({ putPath: () => reply(422, { detail: "没有这个文件：/nope" }) });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-msfragger");
    fireEvent.click(within(row("msfragger")).getByRole("button", { name: "指定路径" }));
    fireEvent.change(await screen.findByTestId("supply-path-input"), { target: { value: "/nope" } });
    const before = calls(fetchMock, /\/api\/tools(\?|$)/).length;
    fireEvent.click(screen.getByTestId("supply-path-save"));
    expect(await screen.findByTestId("supply-path-error")).toHaveTextContent("没有这个文件：/nope");
    expect(screen.getByTestId("supply-path-input")).toBeTruthy();
    expect(calls(fetchMock, /\/api\/tools(\?|$)/).length).toBe(before);
  });

  it("one write at a time per tool: the button is off while the call is out", async () => {
    let release: (r: Response) => void = () => {};
    stubBackend({ putPath: () => new Promise<Response>((res) => { release = res; }) });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-msfragger");
    fireEvent.click(within(row("msfragger")).getByRole("button", { name: "指定路径" }));
    fireEvent.change(await screen.findByTestId("supply-path-input"), { target: { value: "/x" } });
    fireEvent.click(screen.getByTestId("supply-path-save"));
    await waitFor(() => expect(screen.getByTestId("supply-path-save")).toBeDisabled());
    await act(async () => { release(reply(200, { name: "msfragger", rev: "r9", path: "/x" })); });
    await waitFor(() => expect(screen.queryByTestId("supply-path-input")).toBeNull());
  });

  it("clearing the path is offered only where a path was given", async () => {
    const { fetchMock } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-toppic");
    expect(within(row("sage")).queryByRole("button", { name: "清除指定" })).toBeNull();
    fireEvent.click(within(row("toppic")).getByRole("button", { name: "清除指定" }));
    await waitFor(() => expect(calls(fetchMock, /\/toppic\/path/, "DELETE")).toHaveLength(1));
  });

  it("a pointed-at path can be cleared whenever the backend says one is set, working or not", async () => {
    const { fetchMock } = stubBackend({
      tools: [
        tool("sage"),
        // the program was deleted: missing, nothing in use, but the setting is still there
        tool("gone", {
          available: false, state: "missing", source: "missing", unavailable_reason: "程序不存在",
          supply: { path: null, version: null, version_source: null, license: null },
          configured_path: "/old/gone",
        }),
        tool("off", { enabled: false, state: "disabled", source: "disabled", configured_path: "/old/off" }),
        // broken with a path in use, but nothing was pointed at: the bundled program is not ours to clear
        tool("broke", { available: false, state: "broken", source: "broken", unavailable_reason: "缺少 Java" }),
      ],
    });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-gone");
    expect(within(row("sage")).queryByRole("button", { name: "清除指定" })).toBeNull();
    expect(within(row("broke")).queryByRole("button", { name: "清除指定" })).toBeNull();
    expect(within(row("off")).getByRole("button", { name: "清除指定" })).toBeTruthy();
    fireEvent.click(within(row("gone")).getByRole("button", { name: "清除指定" }));
    await waitFor(() => expect(calls(fetchMock, /\/gone\/path/, "DELETE")).toHaveLength(1));
  });

  it("an older scan answer that arrives late is dropped, not shown over the newer one", async () => {
    let releaseOld: (r: Response) => void = () => {};
    let asked = 0;
    stubBackend({
      scan: { complete: true, detect_only: [] },
      scanState: () => {
        asked += 1;
        // the first question is answered last, and says the scan is unfinished
        if (asked === 1) return new Promise<Response>((res) => { releaseOld = res; });
        return undefined;
      },
    });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-sage");
    fireEvent.click(screen.getByRole("button", { name: "重新检测" }));
    await waitFor(() => expect(asked).toBeGreaterThanOrEqual(2));
    await act(async () => {
      releaseOld(reply(200, { generation: 1, detected: true, seconds: 1, taken_at: "t", warnings: [], detect_only: [], complete: false }));
    });
    await act(async () => { await Promise.resolve(); });
    expect(screen.queryByTestId("supply-scan-unfinished")).toBeNull();
    expect(pill("scanning")!.textContent).toBe("依赖未确认");
  });

  it("the license can be confirmed only for a program the customer brought", async () => {
    const { fetchMock } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-ionquant");
    // bundled (required: false) and non-licensed tools have no such control
    expect(within(row("diatracer")).queryByRole("button", { name: "确认许可证" })).toBeNull();
    expect(within(row("sage")).queryByRole("button", { name: "确认许可证" })).toBeNull();
    fireEvent.click(within(row("ionquant")).getByRole("button", { name: "确认许可证" }));
    fireEvent.click(await screen.findByTestId("supply-license-confirmed"));
    fireEvent.change(screen.getByTestId("supply-license-expires"), { target: { value: "2027-01-01" } });
    fireEvent.click(screen.getByTestId("supply-license-save"));
    await waitFor(() => expect(calls(fetchMock, /\/ionquant\/license/, "PUT")).toHaveLength(1));
    expect(JSON.parse(String((calls(fetchMock, /\/ionquant\/license/, "PUT")[0][1] as RequestInit).body)))
      .toEqual({ confirmed: true, expires: "2027-01-01" });
  });

  it("re-detect: POST, the button is off meanwhile, the table is read again", async () => {
    let release: (r: Response) => void = () => {};
    const { fetchMock } = stubBackend({ redetect: () => new Promise<Response>((res) => { release = res; }) });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-sage");
    const btn = screen.getByRole("button", { name: "重新检测" });
    fireEvent.click(btn);
    await waitFor(() => expect(btn).toBeDisabled());
    const before = calls(fetchMock, /\/api\/tools(\?|$)/).length;
    await act(async () => { release(reply(200, { rev: "r9", complete: true, seconds: 1, found: 4, warnings: [] })); });
    await waitFor(() => expect(btn).not.toBeDisabled());
    await waitFor(() => expect(calls(fetchMock, /\/api\/tools(\?|$)/).length).toBeGreaterThan(before));
  });

  it("an unfinished scan is asked about again until it finishes, then the table is read again", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"] });
    const { fetchMock, st } = stubBackend({ scan: { complete: false } });
    render(<ToolManagement threadId="t1" />);
    await vi.waitFor(() => expect(screen.getByTestId("tool-row-sage")).toBeTruthy());
    expect(screen.getByTestId("supply-scan-unfinished")).toBeTruthy();
    const lists = () => calls(fetchMock, /\/api\/tools(\?|$)/).length;
    const before = lists();
    st.scan = { complete: true, detect_only: [] };
    await act(async () => { await vi.advanceTimersByTimeAsync(3500); });
    await vi.waitFor(() => expect(screen.queryByTestId("supply-scan-unfinished")).toBeNull());
    expect(lists()).toBeGreaterThan(before);
    const asked = calls(fetchMock, /\/supply\/state/).length;
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000); });
    expect(calls(fetchMock, /\/supply\/state/).length).toBe(asked);
  });

  it("lists programs found on this machine that the product cannot run yet", async () => {
    stubBackend({ scan: { complete: true, detect_only: [{ tool: "maxquant", label: "MaxQuant", path: "C:/mq/MaxQuantCmd.exe", version: "2.6", reason: "产品暂时没有对应的工具定义，只检测、不能直接运行" }] } });
    render(<ToolManagement threadId="t1" />);
    const box = await screen.findByTestId("supply-detect-only");
    expect(box).toHaveTextContent("MaxQuant");
    expect(box).toHaveTextContent("C:/mq/MaxQuantCmd.exe");
    expect(box).toHaveTextContent("仅检测");
  });

  it("tells that the settings file is being ignored, and which config file was skipped", async () => {
    stubBackend({
      warnings: ["工具设置文件无法读取，已暂时忽略"],
      config_warnings: [{ file: "/etc/t.toml", message: "/etc/t.toml 第 3 行有误", fallback: "已改用内置默认配置", tools: ["noted"], text: "/etc/t.toml 第 3 行有误，已忽略该文件，已改用内置默认配置。修改配置文件后需重启后端才生效。" }],
    });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-noted");
    expect(screen.getByTestId("supply-warnings")).toHaveTextContent("工具设置文件无法读取，已暂时忽略");
    expect(screen.getByTestId("supply-config-warnings")).toHaveTextContent("已改用内置默认配置");
    expect(within(row("noted")).getByTestId("tool-config-note-noted")).toHaveTextContent("按其他配置运行");
    expect(row("noted").textContent).toContain("已改用内置默认配置");
  });

  it("no banner and no note when the backend has no warnings", async () => {
    stubBackend({ tools: TOOLS.filter((t) => t.name !== "noted") });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-sage");
    expect(screen.queryByTestId("supply-warnings")).toBeNull();
    expect(screen.queryByTestId("supply-config-warnings")).toBeNull();
    expect(document.querySelector('[data-testid^="tool-config-note-"]')).toBeNull();
  });

  it("uses platform-appropriate path placeholder from backend supply state", async () => {
    stubBackend({
      scan: { complete: true, detect_only: [], platform: "linux" } as unknown as Opts["scan"],
    });
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-msfragger");
    fireEvent.click(within(row("msfragger")).getByRole("button", { name: "指定路径" }));
    const input = await screen.findByTestId("supply-path-input");
    expect(input).toHaveAttribute("placeholder", "例如 /home/<用户>/tools/MSFragger-4.4.jar");
  });
});
