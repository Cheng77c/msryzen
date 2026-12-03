// 设置 → 工具管理 → 注册工具（设计稿 §2.5，验收第 11 条）：选文件夹 → 检查报告
// → errors 时「注册」禁用；成功后注册表重拉、新工具高亮；400/409/422 各自显示
// 后端给的原因。
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { toast } from "sonner";

import {
  resetToolRegistry,
  type PackInspectReport,
  type RegistryTool,
} from "@/lib/tool-registry/registry";
import { ToolManagement } from "./ToolManagement";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

// The real browser lists directories through /api/list-dir; a stub offers the
// folders these tests pick from.
vi.mock("@/components/thread/file-tree-browser", async () => {
  const { createElement } = await import("react");
  const FOLDERS = ["/packs/bad", "/packs/my-deconv", "/packs/raced", "/packs/dup", "/packs/smoke-fail"];
  return {
    FileTreeBrowser: ({
      mode,
      onSelect,
    }: {
      mode: string;
      onSelect: (path: string) => void;
    }) =>
      createElement(
        "div",
        { "data-testid": "file-browser", "data-mode": mode },
        FOLDERS.map((p) => createElement("button", { key: p, onClick: () => onSelect(p) }, p)),
      ),
  };
});

function tool(name: string, extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: name, summary: "", family: ["bottom-up", "search-engine"],
    version: "1", origin: "builtin", enabled: true, available: true,
    unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
    ...extra,
  };
}

function report(name: string, extra: Partial<PackInspectReport> = {}): PackInspectReport {
  return {
    ok: true, errors: [], name, label: name, version: "0.1", summary: "",
    family: ["deconvolution"], params_count: 3,
    inputs: [{ role: "spectra", type: "mzml" }], outputs: [{ pattern: "*_ms1.feature" }],
    availability: { available: true, reasons: [] },
    has_example: false, size_bytes: 2048,
    ...extra,
  };
}

const REPORTS: Record<string, PackInspectReport> = {
  "/packs/bad": report("bad", {
    ok: false, errors: ["含 hooks.py", "与已有工具 toppic 重名"],
  }),
  "/packs/my-deconv": report("my-deconv", {
    label: "My Deconv",
    availability: { available: false, reasons: ["找不到程序 deconv"] },
    has_example: true, size_bytes: 123456,
  }),
  "/packs/raced": report("raced"),
  "/packs/dup": report("dup"),
  "/packs/smoke-fail": report("smoke-fail", { has_example: true }),
};

function reply(status: number, body?: unknown): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body } as Response;
}

const isList = (url: string) => /\/api\/tools(\?|$)/.test(url);

function stubBackend() {
  const state = { n: 1, tools: [tool("toppic", { label: "TopPIC" })] };
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const body = init?.body ? (JSON.parse(String(init.body)) as { path: string; smoke?: boolean }) : null;
    if (url.endsWith("/api/tools/packs/inspect")) return reply(200, REPORTS[body!.path]);
    if (url.endsWith("/api/tools/packs") && init?.method === "POST") {
      switch (body!.path) {
        case "/packs/raced":
          return reply(400, { errors: ["含符号链接 data/link"] });
        case "/packs/dup":
          return reply(409, { detail: "与已有工具 dup 重名" });
        case "/packs/smoke-fail":
          return reply(422, { smoke: { ok: false, reasons: ["示例运行退出码 1"] } });
      }
      const added = tool("my-deconv", {
        label: "My Deconv", origin: "user", family: ["deconvolution"], version: "0.1",
      });
      state.n += 1;
      state.tools = [...state.tools, added];
      return reply(201, { tool: added, smoke: { ran: !!body!.smoke, ok: true, reasons: [] } });
    }
    if (isList(url)) return reply(200, { rev: `r${state.n}`, tools: state.tools, invalid: [] });
    return reply(404, {});
  });
  vi.stubGlobal("fetch", fetchMock);
  const calls = (pred: (url: string, init?: RequestInit) => boolean) =>
    fetchMock.mock.calls.filter(([u, i]) => pred(String(u), i as RequestInit | undefined));
  return {
    listCalls: () => calls((u) => isList(u)).length,
    registerBodies: () =>
      calls((u, i) => u.endsWith("/api/tools/packs") && i?.method === "POST").map(
        ([, i]) => JSON.parse(String((i as RequestInit).body)),
      ),
  };
}

/** Open the register flow and pick one of the stub's folders. */
async function pick(path: string) {
  fireEvent.click(await screen.findByRole("button", { name: "＋ 注册工具" }));
  const browser = await screen.findByTestId("file-browser");
  expect(browser).toHaveAttribute("data-mode", "directory");
  fireEvent.click(within(browser).getByRole("button", { name: path }));
  return screen.findByTestId("pack-report");
}

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
  vi.mocked(toast.success).mockClear();
  vi.mocked(toast.error).mockClear();
});

describe("register a tool pack", () => {
  it("lists the inspection's errors and keeps 注册 disabled", async () => {
    const { registerBodies } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-toppic");

    const card = await pick("/packs/bad");

    expect(screen.queryByTestId("file-browser")).toBeNull();
    const errors = within(card).getByTestId("pack-report-errors");
    expect(errors).toHaveTextContent("含 hooks.py");
    expect(errors).toHaveTextContent("与已有工具 toppic 重名");
    const submit = within(card).getByRole("button", { name: "注册" });
    expect(submit).toBeDisabled();
    fireEvent.click(submit);
    expect(registerBodies()).toHaveLength(0);
  });

  it("registers with the example run ticked by default, reloads the registry and highlights the new tool", async () => {
    const { listCalls, registerBodies } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-toppic");
    expect(listCalls()).toBe(1);

    const card = await pick("/packs/my-deconv");

    // The report: name, version, params, inputs/outputs, environment, example, size.
    for (const text of [
      "My Deconv", "0.1", "3 个", "spectra", "*_ms1.feature", "找不到程序 deconv", "含示例", "120.6 KB",
    ]) {
      expect(card).toHaveTextContent(text);
    }
    const smoke = within(card).getByLabelText("注册前使用示例数据验证");
    expect(smoke).toBeChecked();

    fireEvent.click(within(card).getByRole("button", { name: "注册" }));

    const row = await screen.findByTestId("tool-row-my-deconv");
    expect(row).toHaveAttribute("data-highlighted", "true");
    expect(screen.getByTestId("tool-row-toppic")).not.toHaveAttribute("data-highlighted");
    expect(registerBodies()).toEqual([{ path: "/packs/my-deconv", smoke: true }]);
    expect(listCalls()).toBe(2);
    expect(toast.success).toHaveBeenCalledWith(expect.stringContaining("My Deconv"));
    expect(screen.queryByTestId("pack-report")).toBeNull();
  });

  it.each([
    ["/packs/raced", 400, "含符号链接 data/link"],
    ["/packs/dup", 409, "与已有工具 dup 重名"],
    ["/packs/smoke-fail", 422, "示例运行退出码 1"],
  ])("a %s refusal (%i) shows the backend's reason and registers nothing", async (path, _status, reason) => {
    const { listCalls, registerBodies } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-toppic");

    const card = await pick(path);
    // No example → no checkbox, and the run is not asked for.
    expect(within(card).queryByLabelText("注册前使用示例数据验证") === null).toBe(
      !REPORTS[path].has_example,
    );
    fireEvent.click(within(card).getByRole("button", { name: "注册" }));

    expect(await within(card).findByTestId("pack-refusal")).toHaveTextContent(reason);
    expect(registerBodies()).toEqual([{ path, smoke: !!REPORTS[path].has_example }]);
    expect(listCalls()).toBe(1);
    expect(screen.queryAllByTestId(/^tool-row-/)).toHaveLength(1);
  });
});
