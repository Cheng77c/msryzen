// 设置 → 工具管理（设计稿 §2.5，验收第 10 条）：开关调用 PUT 且失败回滚；
// 删除按钮只给用户注册的工具；筛选与计数正确；加载失败的工具包也要列出来，
// 否则它既不出现在工具面板里、也没有任何地方能删掉它。
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { toast } from "sonner";

import {
  resetToolRegistry,
  type InvalidPack,
  type RegistryTool,
} from "@/lib/tool-registry/registry";
import { ToolManagement } from "./ToolManagement";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

function tool(name: string, extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: name, summary: "", family: ["bottom-up", "search-engine"],
    version: "1.0", origin: "builtin", enabled: true, available: true,
    unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
    ...extra,
  };
}

// msbooster sits between the two search engines so the table has to cluster
// rows by family on its own.
const TOOLS: RegistryTool[] = [
  tool("msfragger", {
    label: "MSFragger", version: "4.1",
    available: false, unavailable_reason: "找不到程序 msfragger",
  }),
  tool("msbooster", { label: "MSBooster", family: ["bottom-up", "rescoring"], enabled: false }),
  tool("sage", { label: "Sage", origin: "builtin", version: "0.14" }),
  tool("my-deconv", { label: "my-deconv", family: ["deconvolution"], origin: "user", version: "0.1" }),
  tool("ws-demo", { label: "WS Demo", family: ["database"], origin: "workspace" }),
];

// D116：环境检查看不到真正要跑的程序时的第三态。老后端不发 `verified`，
// 缺省当作「已检查」，所以上面那些夹具的行为不变。
const UNVERIFIED = tool("wrapped", {
  label: "Wrapped", family: ["utility"], origin: "user",
  available: false, verified: false,
  unavailable_reason: "无法确认依赖：`default_binary` 声明的是 bash，真正要跑的程序写在参数里",
});

function reply(status: number, body?: unknown): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body } as Response;
}

const isList = (url: string) => /\/api\/tools(\?|$)/.test(url);

function stubBackend(invalid: InvalidPack[] = [], extra: RegistryTool[] = []) {
  const state = {
    n: 1,
    // `extra` 默认空数组：现有用例的计数断言（「5 个工具 · …」）原样成立。
    tools: [...TOOLS, ...extra].map((t) => ({ ...t })),
    invalid: [...invalid],
  };
  let releaseSage: (() => void) | null = null;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const put = /\/api\/tools\/([^/?]+)\/enabled$/.exec(url);
    if (method === "PUT" && put) {
      const name = decodeURIComponent(put[1]);
      if (name === "sage") {
        return new Promise<Response>((resolve) => {
          releaseSage = () => resolve(reply(500, { detail: "写入设置失败" }));
        });
      }
      const { enabled } = JSON.parse(String(init!.body)) as { enabled: boolean };
      state.n += 1;
      state.tools = state.tools.map((t) => (t.name === name ? { ...t, enabled } : t));
      return reply(200, { name, enabled, rev: `r${state.n}` });
    }
    // The delete now carries where the row sits (`?origin=…&path=…`), so the
    // name is matched ahead of the query rather than at the end of the URL.
    const del = /\/api\/tools\/packs\/([^/?]+)(?:\?|$)/.exec(url);
    if (method === "DELETE" && del) {
      const name = decodeURIComponent(del[1]);
      state.n += 1;
      state.tools = state.tools.filter((t) => t.name !== name);
      state.invalid = state.invalid.filter((p) => p.name !== name);
      return reply(204);
    }
    if (isList(url)) {
      return reply(200, { rev: `r${state.n}`, tools: state.tools, invalid: state.invalid });
    }
    return reply(404, {});
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, releaseSage: () => releaseSage?.() };
}

const row = (name: string) => screen.getByTestId(`tool-row-${name}`);
const rows = () => screen.queryAllByTestId(/^tool-row-/).map((el) => el.dataset.testid!.slice(9));
const cells = (name: string) => within(row(name)).getAllByRole("cell");
const pills = (name: string) =>
  [...row(name).querySelectorAll<HTMLElement>("[data-status]")].map((el) => [
    el.dataset.status,
    el.textContent,
  ]);

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.mocked(toast.error).mockClear();
  vi.mocked(toast.success).mockClear();
});

describe("ToolManagement", () => {
  it("「依赖未确认」与「环境不可用」显示成两句不同的话", async () => {
    // D116：说错会把人引向完全不同的排查方向——一个去装程序，一个去改声明。
    // 两行并排断言，因为这条规则的全部价值就在于它们不同。
    stubBackend([], [UNVERIFIED]);
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-wrapped");
    expect(pills("wrapped")).toEqual([["unverified", "依赖未确认"]]);
    expect(pills("msfragger")).toEqual([["unavailable", "环境不可用"]]);
    // 原因要摆出来，否则用户只看到一个没解释的黄色状态。
    expect(row("wrapped").textContent).toContain("无法确认依赖");
  });

  it("老后端不发 verified 时按「已检查」处理", async () => {
    // 向后兼容：字段缺省不等于「无法确认」，否则升级前的每个工具都会变黄。
    stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-msfragger");
    expect(pills("msfragger")).toEqual([["unavailable", "环境不可用"]]);
  });

  it("counts tools, filters by status and searches name / family", async () => {
    // b58e3348：来源并入功能族列，表格共六列。
    stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-sage");

    expect(screen.getByTestId("tool-counts")).toHaveTextContent(
      "5 个工具 · 已停用 1 · 环境不可用 1",
    );
    // Rows cluster by functional family (first appearance order), not by panel tag.
    expect(rows()).toEqual(["msfragger", "sage", "msbooster", "my-deconv", "ws-demo"]);
    expect(row("sage").tagName).toBe("TR");

    expect(screen.getAllByRole("columnheader").map((th) => th.textContent)).toEqual([
      "工具", "功能族", "版本", "状态", "启用", "操作",
    ]);
    // The header row stays put while the table body scrolls.
    for (const th of screen.getAllByRole("columnheader")) expect(th).toHaveClass("sticky", "top-0");

    // One cell per column: label over name, family and origin, version, status, switch, actions.
    const fragger = cells("msfragger");
    expect(fragger).toHaveLength(6);
    expect(fragger[0]).toHaveTextContent("MSFragger");
    expect(within(fragger[0]).getByText("msfragger")).toHaveClass("font-mono");
    expect(fragger[1]).toHaveTextContent("搜库引擎");
    expect(fragger[1]).toHaveTextContent("内置");
    expect(fragger[2]).toHaveTextContent("4.1");
    expect(cells("msbooster")[1]).toHaveTextContent("重打分");
    expect(cells("sage")[1]).toHaveTextContent("内置");
    expect(cells("sage")[2]).toHaveTextContent("0.14");
    expect(cells("my-deconv")[1]).toHaveTextContent("用户注册");
    expect(cells("ws-demo")[1]).toHaveTextContent("当前项目");

    // Status pills: environment and user choice are shown side by side, never merged.
    expect(pills("sage")).toEqual([["available", "可用"]]);
    expect(pills("msbooster")).toEqual([["disabled", "已停用"]]);
    expect(pills("msfragger")).toEqual([["unavailable", "环境不可用"]]);
    const reason = within(cells("msfragger")[3]).getByText("找不到程序 msfragger");
    expect(reason).toHaveClass("truncate");
    expect(reason).toHaveAttribute("title", "找不到程序 msfragger");

    fireEvent.click(screen.getByRole("button", { name: "已停用" }));
    expect(rows()).toEqual(["msbooster"]);
    fireEvent.click(screen.getByRole("button", { name: "不可用" }));
    expect(rows()).toEqual(["msfragger"]);
    fireEvent.click(screen.getByRole("button", { name: "已启用" }));
    expect(rows()).toEqual(["msfragger", "sage", "my-deconv", "ws-demo"]);

    fireEvent.click(screen.getByRole("button", { name: "全部" }));
    fireEvent.change(screen.getByPlaceholderText("搜索名称/族…"), { target: { value: "RESCOR" } });
    expect(rows()).toEqual(["msbooster"]);
    fireEvent.change(screen.getByPlaceholderText("搜索名称/族…"), { target: { value: "sage" } });
    expect(rows()).toEqual(["sage"]);
  });

  it("a switch PUTs the new state and the list follows the reloaded registry", async () => {
    // b58e3348：来源并入功能族列，启用开关随列序前移。
    const { fetchMock } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    const sw = await screen.findByRole("switch", { name: "启用 MSBooster" });
    expect(sw).toHaveAttribute("aria-checked", "false");

    fireEvent.click(sw);

    await waitFor(() => expect(pills("msbooster")).toEqual([["available", "可用"]]));
    expect(sw).toHaveAttribute("aria-checked", "true");
    expect(cells("msbooster")[4]).toContainElement(sw);
    expect(fetchMock).toHaveBeenCalledWith("/api/api/tools/msbooster/enabled", {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ enabled: true }),
    });
    expect(screen.getByTestId("tool-counts")).toHaveTextContent("已停用 0");
  });

  it("a failed switch flips at once, then rolls back and toasts the backend's reason", async () => {
    const { releaseSage } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    const sw = await screen.findByRole("switch", { name: "启用 Sage" });
    expect(sw).toHaveAttribute("aria-checked", "true");

    fireEvent.click(sw);
    expect(sw).toHaveAttribute("aria-checked", "false"); // optimistic

    await act(async () => releaseSage());
    await waitFor(() => expect(sw).toHaveAttribute("aria-checked", "true"));
    expect(toast.error).toHaveBeenCalledWith(expect.stringContaining("写入设置失败"));
  });

  it("only a user-registered tool can be deleted, and only after confirming", async () => {
    // b58e3348：来源并入功能族列，操作列随之左移。
    const { fetchMock } = stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-my-deconv");

    const deletes = screen.getAllByRole("button", { name: /删除/ });
    expect(deletes).toHaveLength(1);
    expect(within(cells("my-deconv")[5]).getByRole("button", { name: /删除/ })).toBe(deletes[0]);

    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    fireEvent.click(deletes[0]);
    expect(confirm).toHaveBeenCalledTimes(1);
    const deleted = () =>
      fetchMock.mock.calls.filter(([, i]) => (i as RequestInit | undefined)?.method === "DELETE");
    expect(deleted()).toHaveLength(0);

    confirm.mockReturnValue(true);
    fireEvent.click(deletes[0]);
    await waitFor(() => expect(screen.queryByTestId("tool-row-my-deconv")).toBeNull());
    expect(deleted()).toHaveLength(1);
    expect(String(deleted()[0][0])).toBe("/api/api/tools/packs/my-deconv?origin=user");
  });

  it("lists a pack that failed to load, with its reason, and deletes the user one", async () => {
    // b58e3348：加载失败工具的来源显示在功能族列。
    const INVALID: InvalidPack[] = [
      { name: "broken-pack", reason: "unknown manifest keys: foo", origin: "user" },
      { name: "ws-broken", reason: "scripts/ 下不允许 hooks.py", origin: "workspace" },
    ];
    const { fetchMock } = stubBackend(INVALID);
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-broken-pack");

    // Failed packs lead the table — they are the rows nothing else explains.
    expect(rows().slice(0, 2)).toEqual(["broken-pack", "ws-broken"]);
    expect(screen.getByTestId("tool-counts")).toHaveTextContent("加载失败 2");
    expect(pills("broken-pack")).toEqual([["invalid", "加载失败"]]);
    const reason = screen.getByTestId("invalid-reason-broken-pack");
    expect(reason).toHaveTextContent("unknown manifest keys: foo");
    expect(reason).toHaveAttribute("title", "unknown manifest keys: foo");
    expect(cells("broken-pack")[1]).toHaveTextContent("用户注册");
    expect(cells("ws-broken")[1]).toHaveTextContent("当前项目");
    expect(within(row("broken-pack")).queryByRole("switch")).toBeNull();

    // Only the user pack can be removed from here; the workspace one is the
    // conversation's own and is not under global management.
    expect(within(row("ws-broken")).queryByRole("button", { name: /删除/ })).toBeNull();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(within(row("broken-pack")).getByRole("button", { name: /删除/ }));

    await waitFor(() => expect(screen.queryByTestId("tool-row-broken-pack")).toBeNull());
    const deleted = fetchMock.mock.calls.filter(
      ([, i]) => (i as RequestInit | undefined)?.method === "DELETE",
    );
    expect(deleted).toHaveLength(1);
    expect(String(deleted[0][0])).toBe("/api/api/tools/packs/broken-pack?origin=user");

    // They carry no 启用 state, so the two switch filters leave them out.
    fireEvent.click(screen.getByRole("button", { name: "已启用" }));
    expect(rows()).not.toContain("ws-broken");
    fireEvent.click(screen.getByRole("button", { name: "不可用" }));
    expect(rows()).toContain("ws-broken");
  });

  // B5: a draft in the conversation's workspace and a registered pack can carry
  // the same name — that clash is why the draft fails to load. The row must say
  // where it really sits, offer no delete when it is the workspace copy, and
  // name that place when it is the user one; deleting by name alone removed the
  // registered pack instead. B13 rides along: the table follows the reloaded
  // registry, without reopening settings.
  it("a failed draft says which directory it sits in, and the delete names it", async () => {
    // b58e3348：项目来源和目录提示合并到功能族列。
    const INVALID: InvalidPack[] = [
      {
        name: "msgfplus", reason: "would shadow the pack registered in settings",
        origin: "workspace", path: "/ws/t1/.msryzen/toolpacks/msgfplus",
      },
      {
        name: "broken-pack", reason: "unknown manifest keys: foo",
        origin: "user", path: "/home/u/.topdown/toolpacks/broken-pack",
      },
    ];
    const { fetchMock } = stubBackend(INVALID);
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-msgfplus");

    expect(cells("msgfplus")[1]).toHaveTextContent("当前项目");
    // 后端给的真实目录挂在来源格的 title 上。
    expect(cells("msgfplus")[1]).toHaveAttribute(
      "title", "/ws/t1/.msryzen/toolpacks/msgfplus",
    );
    expect(within(row("msgfplus")).queryByRole("button", { name: /删除/ })).toBeNull();

    vi.spyOn(window, "confirm").mockReturnValue(true);
    fireEvent.click(within(row("broken-pack")).getByRole("button", { name: /删除/ }));

    await waitFor(() => expect(screen.queryByTestId("tool-row-broken-pack")).toBeNull());
    // The workspace draft is untouched: only the row that was asked for went.
    expect(screen.getByTestId("tool-row-msgfplus")).toBeTruthy();
    const deleted = fetchMock.mock.calls.filter(
      ([, i]) => (i as RequestInit | undefined)?.method === "DELETE",
    );
    expect(deleted).toHaveLength(1);
    expect(String(deleted[0][0])).toBe(
      "/api/api/tools/packs/broken-pack?origin=user",
    );
  });

  it("a workspace tool has no switch and says it is outside global management", async () => {
    stubBackend();
    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-ws-demo");

    expect(within(row("ws-demo")).queryByRole("switch")).toBeNull();
    expect(row("ws-demo")).toHaveTextContent("项目内的工具不参与全局管理");
    expect(screen.getAllByRole("switch")).toHaveLength(4);
  });

  it("hides ToolsCatalogPanel and renders the streamlined tool registry table", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/tools/catalog")) {
        return reply(200, {
          managed_install_available: true,
          product_version: "0.2.0-beta.1",
          wizard_completed: false,
          scenarios: [],
          modules: [],
          restricted: [],
        });
      }
      if (isList(url)) return reply(200, { rev: "r1", tools: TOOLS, invalid: [] });
      return reply(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<ToolManagement threadId="t1" />);
    await screen.findByTestId("tool-row-sage");
    expect(screen.queryByTestId("tools-catalog-panel")).toBeNull();
    expect(fetchMock.mock.calls.some(([input]) => String(input).endsWith("/api/tools/catalog"))).toBe(false);
  });
});
