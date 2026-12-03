// 设置 → 连接（轨道 settings-mcp）。
//
// 钉住后端 docstring 写死的三条契约：
//
//  1. 状态有四个值，`invalid` 不是「什么都没有」——四行各自渲染，且四态都
//     **同时**给形状与文字，不靠颜色单独表意；
//  2. 坏条目的原因**完整显示**，不截断、不塞进 tooltip；
//  3. **GET 不连接**：进页面时那一发请求不带 `probe`，只有点「测试连接」
//     才带 `probe=true`。这条两侧各验一次，两侧结论必须不同。
//
// 另外钉住开关：PUT 只写一个布尔，成功后按后端的新状态重拉（仍不带 probe），
// 失败回滚回后端原来的值。
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { toast } from "sonner";

import { ExtensionsManagement } from "./ExtensionsManagement";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

/** 真实的一条长原因（`config.py` 对 `expose: ["*"]` 的报错原文）。截断或塞进
 *  tooltip 的实现会在这条上露馅。 */
const LONG_REASON =
  'expose: ["*"] is not supported: an approval key must be decidable before ' +
  "anything connects, so every tool is named explicitly";

const SERVERS = [
  {
    name: "tooluniverse",
    enabled: true,
    transport: "stdio",
    status: "connected",
    invalid_reason: null,
    tools: [
      { name: "search", summary: "按关键词检索文献。", risk: "low" },
      { name: "fetch", summary: "", risk: "high" },
    ],
    missing: ["download"],
  },
  {
    name: "notes",
    enabled: true,
    transport: "stdio",
    status: "configured",
    invalid_reason: null,
    tools: [{ name: "list", summary: "", risk: "medium" }],
    missing: [],
  },
  {
    name: "archive",
    enabled: false,
    transport: "stdio",
    status: "disabled",
    invalid_reason: null,
    tools: [{ name: "read", summary: "", risk: "high" }],
    missing: [],
  },
  {
    name: "wildcard",
    enabled: false,
    transport: null,
    status: "invalid",
    invalid_reason: LONG_REASON,
    tools: [],
    missing: [],
  },
];

const LIST = { servers: SERVERS };

/** 点过「测试连接」之后后端给的样子：未连接的那台连上了。 */
const PROBED = {
  servers: SERVERS.map((s) =>
    s.name === "notes"
      ? {
          ...s,
          status: "connected",
          tools: [{ name: "list", summary: "列出笔记。", risk: "medium" }],
        }
      : s,
  ),
};

interface Stub {
  list?: unknown;
  probe?: unknown;
  listFails?: boolean;
  putFails?: boolean;
}

interface Call {
  url: string;
  method: string;
  body?: string;
}

function stubFetch({ list = LIST, probe = PROBED, listFails = false, putFails = false }: Stub = {}) {
  const calls: Call[] = [];
  const reply = (ok: boolean, status: number, body: unknown) =>
    ({ ok, status, json: async () => body }) as Response;
  const mock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = (init?.method ?? "GET").toUpperCase();
    calls.push({ url, method, body: init?.body as string | undefined });
    if (method === "PUT") {
      return putFails
        ? reply(false, 400, {})
        : reply(true, 200, JSON.parse(String(init?.body ?? "{}")));
    }
    if (listFails) return reply(false, 500, {});
    return reply(true, 200, url.includes("probe=true") ? probe : list);
  });
  vi.stubGlobal("fetch", mock);
  return { mock, calls };
}

const gets = (calls: Call[]) => calls.filter((c) => c.method === "GET");

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

describe("设置 → 连接", () => {
  it("四种状态各渲染一行，每一行都同时给形状与文字", async () => {
    stubFetch();
    render(<ExtensionsManagement />);

    const page = await screen.findByRole("region", { name: "连接" });
    expect(within(page).getByRole("heading", { level: 2 })).toHaveTextContent("连接");

    const expected: Record<string, string> = {
      tooluniverse: "已连接",
      notes: "未连接",
      archive: "已停用",
      wildcard: "无法使用",
    };
    const shapes = new Set<string>();
    for (const [name, label] of Object.entries(expected)) {
      const row = await screen.findByTestId(`extension-row-${name}`);
      const pill = within(row).getByTestId(`extension-status-${name}`);
      // 文字：四态各有各的说法，不是同一个词配不同颜色。
      expect(pill).toHaveTextContent(label);
      // 形状：文字之外还有一个形状标记，四态互不相同。
      const shape = within(pill).getByTestId(`extension-shape-${name}`);
      expect(shape.textContent?.trim()).toBeTruthy();
      shapes.add(shape.textContent!.trim());
    }
    expect(shapes.size).toBe(4);

    expect(screen.getByTestId("extensions-counts")).toHaveTextContent(
      "共 4 项 · 1 项无法使用",
    );
  });

  it("条目坏掉的那一行原因完整显示，不截断也不藏进 tooltip", async () => {
    stubFetch();
    render(<ExtensionsManagement />);

    const reason = await screen.findByTestId("invalid-reason-wildcard");
    // 完整：逐字相等，不是「前 220 像素」。
    expect(reason.textContent).toBe(LONG_REASON);
    // 不是 tooltip：内容就在页面上，不靠 title 才看得见。
    expect(reason).not.toHaveAttribute("title");
    expect(reason.className).not.toMatch(/truncate|line-clamp/);
    // 条目本身读不出来的那一条没有开关可点——它没有「启用」这个状态。
    expect(screen.queryByTestId("extension-switch-wildcard")).toBeNull();
  });

  it("起不来的那台照样能关掉——只有条目本身读不出来的才没有开关", async () => {
    // 两条都是 `invalid`，区别只在 `transport`：条目没解析成功的那条是 null。
    // 按状态判会把一台配置没问题、只是此刻连不上的连接变成关不掉的，而那正是
    // 用户最想关掉它的时候（真浏览器 e2e 抓到的）。
    stubFetch({
      list: {
        servers: [
          {
            name: "offline",
            enabled: true,
            transport: "stdio",
            status: "invalid",
            invalid_reason: "BrokenResourceError",
            tools: [],
            missing: [],
          },
          SERVERS[3],
        ],
      },
    });
    render(<ExtensionsManagement />);

    expect(await screen.findByTestId("extension-switch-offline")).toBeChecked();
    expect(screen.queryByTestId("extension-switch-wildcard")).toBeNull();
  });

  it("进页面那一发不带 probe", async () => {
    const { calls } = stubFetch();
    render(<ExtensionsManagement />);

    await screen.findByTestId("extension-row-notes");
    expect(gets(calls)).toHaveLength(1);
    expect(gets(calls)[0].url).toBe("/api/extensions/mcp-servers");
    expect(gets(calls)[0].url).not.toContain("probe");
  });

  it("点「测试连接」那一发带 probe=true，并按回来的结果更新", async () => {
    const { calls } = stubFetch();
    const user = userEvent.setup();
    render(<ExtensionsManagement />);

    await screen.findByTestId("extension-row-notes");
    await user.click(screen.getByTestId("extensions-probe"));

    await waitFor(() => expect(gets(calls)).toHaveLength(2));
    expect(gets(calls)[1].url).toBe("/api/extensions/mcp-servers?probe=true");
    await waitFor(() =>
      expect(screen.getByTestId("extension-status-notes")).toHaveTextContent("已连接"),
    );
  });

  it("测试连接失败时说明未能完成，列表照旧", async () => {
    const { mock } = stubFetch();
    const user = userEvent.setup();
    render(<ExtensionsManagement />);

    await screen.findByTestId("extension-row-notes");
    mock.mockImplementationOnce(
      async () => ({ ok: false, status: 502, json: async () => ({}) }) as Response,
    );
    await user.click(screen.getByTestId("extensions-probe"));

    await waitFor(() => expect(toast.error).toHaveBeenCalled());
    expect(String(vi.mocked(toast.error).mock.calls[0][0])).toContain("测试连接未能完成");
    expect(screen.getByTestId("extension-status-notes")).toHaveTextContent("未连接");
  });

  it("展开一项，能看到它提供给模型的工具、风险，以及配置里列了但没提供的那些", async () => {
    stubFetch();
    const user = userEvent.setup();
    render(<ExtensionsManagement />);

    await user.click(await screen.findByTestId("extension-tools-tooluniverse"));
    const panel = await screen.findByTestId("extension-tools-panel-tooluniverse");
    expect(panel).toHaveTextContent("search");
    expect(panel).toHaveTextContent("按关键词检索文献。");
    expect(panel).toHaveTextContent("低风险");
    // 没有说明的工具不留空白，直说暂无说明。
    expect(panel).toHaveTextContent("fetch");
    expect(panel).toHaveTextContent("暂无说明");
    expect(panel).toHaveTextContent("高风险");
    // 配置里列了、连接没提供的，单独说明——不然它在界面上等于不存在。
    expect(panel).toHaveTextContent("配置中列出、连接未提供：download");
  });

  it("开关写一个布尔，成功后重新取一次列表，而且仍然不带 probe", async () => {
    const { calls } = stubFetch();
    const user = userEvent.setup();
    render(<ExtensionsManagement />);

    await screen.findByTestId("extension-row-notes");
    await user.click(screen.getByTestId("extension-switch-notes"));

    const put = await waitFor(() => {
      const hit = calls.find((c) => c.method === "PUT");
      expect(hit).toBeDefined();
      return hit!;
    });
    expect(put.url).toBe("/api/extensions/mcp-servers/notes/enabled");
    expect(JSON.parse(put.body!)).toEqual({ enabled: false });
    await waitFor(() => expect(gets(calls)).toHaveLength(2));
    expect(gets(calls)[1].url).toBe("/api/extensions/mcp-servers");
  });

  it("开关失败时回到后端原来的值，并说明哪一项没能停用", async () => {
    stubFetch({ putFails: true });
    const user = userEvent.setup();
    render(<ExtensionsManagement />);

    const toggle = await screen.findByTestId("extension-switch-notes");
    expect(toggle).toBeChecked();
    await user.click(toggle);

    await waitFor(() => expect(toast.error).toHaveBeenCalled());
    expect(String(vi.mocked(toast.error).mock.calls[0][0])).toContain("notes");
    await waitFor(() =>
      expect(screen.getByTestId("extension-switch-notes")).toBeChecked(),
    );
    expect(screen.getByTestId("extension-status-notes")).toHaveTextContent("未连接");
  });

  it("一项都没配置时说明这一类是什么，不留白板", async () => {
    stubFetch({ list: { servers: [] } });
    render(<ExtensionsManagement />);

    expect(await screen.findByText("尚未配置任何连接。")).toBeInTheDocument();
    // 读到 0 项与读不到必须长得不一样。
    expect(screen.queryByText("连接信息暂时无法读取。")).toBeNull();
  });

  it("读不到时给一句话，并且不报数", async () => {
    stubFetch({ listFails: true });
    render(<ExtensionsManagement />);

    expect(await screen.findByText("连接信息暂时无法读取。")).toBeInTheDocument();
    expect(screen.queryByTestId("extensions-counts")).toBeNull();
  });

  it("整份配置文件坏掉时，把它当成一条坏条目显示，而不是一片空白", async () => {
    stubFetch({
      list: {
        servers: [
          {
            name: "<file>",
            enabled: false,
            transport: null,
            status: "invalid",
            invalid_reason: "malformed JSON: Expecting property name: line 1 column 2",
            tools: [],
            missing: [],
          },
        ],
      },
    });
    render(<ExtensionsManagement />);

    const row = await screen.findByTestId("extension-row-<file>");
    // 名字位上不显示这个内部占位符，显示的是它指的东西。
    expect(row).toHaveTextContent("配置文件");
    expect(row).not.toHaveTextContent("<file>");
    expect(screen.getByTestId("invalid-reason-<file>").textContent).toBe(
      "malformed JSON: Expecting property name: line 1 column 2",
    );
  });
});
