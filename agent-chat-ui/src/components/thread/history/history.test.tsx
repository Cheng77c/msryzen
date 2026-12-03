// 侧栏（设计稿 §12）：品牌图标 + 折叠、新建对话与搜索两个普通行、浅灰选中底的列表、底部唯一的设置入口；
// 语言切换不在侧栏；窄屏抽屉里新建、设置、清理历史齐全，选中对话后抽屉关闭。
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import ThreadHistory from "./index";

const media = vi.hoisted(() => ({ large: true }));
vi.mock("@/hooks/useMediaQuery", () => ({ useMediaQuery: () => media.large }));
const BASE_THREADS = [
  { thread_id: "t1", values: { messages: [{ type: "human", id: "m1", content: "用 TopPIC 搜库" }] } },
  { thread_id: "t2", values: { messages: [{ type: "human", id: "m2", content: "核对开放搜索参数" }] } },
];
const list = vi.hoisted(() => ({
  threads: [] as unknown[],
  meta: { totals: {} as Record<string, number>, projects: [] as Array<{ path: string; added_at: string }> },
  loadMoreThreads: vi.fn(async () => {}),
  removeProject: vi.fn(async () => {}),
}));
vi.mock("@/providers/Thread", () => ({
  useThreads: () => ({
    threads: list.threads,
    getThreads: async () => [],
    setThreads: () => {},
    threadsLoading: false,
    setThreadsLoading: () => {},
    listMeta: list.meta,
    loadMoreThreads: list.loadMoreThreads,
    surfaceThread: () => {},
    addProject: async () => {},
    removeProject: list.removeProject,
  }),
}));
const activity = vi.hoisted(() => ({
  states: {} as Record<string, string>,
  unread: new Set<string>(),
}));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({
    rowStateOf: (id: string) => activity.states[id] ?? "idle",
    unreadOf: (id: string) => activity.unread.has(id),
    notify: { system: false, showTitle: true },
    setNotify: async () => {},
  }),
}));
vi.mock("@/components/settings/SettingsView", () => ({
  SettingsView: ({ open }: { open: boolean }) =>
    open ? <div role="dialog" aria-label="settings-stub" /> : null,
}));

beforeEach(() => {
  activity.states = {};
  activity.unread = new Set();
  media.large = true;
  list.threads = BASE_THREADS;
  list.meta = { totals: {}, projects: [] };
  list.loadMoreThreads.mockClear();
  list.removeProject.mockClear();
});
afterEach(cleanup);

function renderSidebar(searchParams = "?threadId=t1") {
  const onUrlUpdate = vi.fn();
  render(
    <NuqsTestingAdapter searchParams={searchParams} onUrlUpdate={onUrlUpdate}>
      <ThreadHistory />
    </NuqsTestingAdapter>,
  );
  return onUrlUpdate;
}

describe("侧栏（桌面宽度）", () => {
  it("品牌、收起按钮、新建对话主按钮、对话列表、底部设置，一样不缺", () => {
    renderSidebar();
    const side = screen.getByTestId("app-sidebar");
    expect(side).toHaveTextContent("MSRyzen");
    expect(screen.getByRole("button", { name: "收起侧栏" })).toBeInTheDocument();
    expect(screen.getByTestId("sidebar-new-chat")).toHaveTextContent("新建对话");
    expect(screen.getByRole("button", { name: /用 TopPIC 搜库/ })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "设置" })).toHaveLength(1);
  });

  it("当前对话带 aria-current 与浅灰圆角选中底（无彩色竖条），其余没有", () => {
    renderSidebar("?threadId=t2");
    const cur = screen.getByRole("button", { name: /核对开放搜索参数/ });
    expect(cur).toHaveAttribute("aria-current", "page");
    expect(cur.className).toContain("bg-selected");
    expect(cur.className).not.toContain("before:");
    const other = screen.getByRole("button", { name: /用 TopPIC 搜库/ });
    expect(other).not.toHaveAttribute("aria-current");
  });

  it("新建对话与搜索是图标 + 文字的普通行（不是深色主按钮）", () => {
    renderSidebar();
    const newChat = screen.getByTestId("sidebar-new-chat");
    expect(newChat.className).not.toContain("bg-primary");
    expect(newChat.querySelector("svg")).not.toBeNull();
    const search = screen.getByTestId("sidebar-search");
    expect(search).toHaveTextContent("搜索");
    expect(search.querySelector("svg")).not.toBeNull();
  });

  it("搜索：点开是输入框，只在本地按标题过滤；无匹配有提示；Esc 收起并恢复列表", async () => {
    renderSidebar();
    await userEvent.click(screen.getByTestId("sidebar-search"));
    const input = screen.getByRole("searchbox", { name: "搜索对话" });
    expect(input).toHaveFocus();
    await userEvent.type(input, "toppic");
    expect(screen.getByRole("button", { name: /用 TopPIC 搜库/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /核对开放搜索参数/ })).toBeNull();
    await userEvent.clear(input);
    await userEvent.type(input, "不存在的标题");
    expect(screen.getByText("没有匹配的对话")).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("searchbox")).toBeNull();
    expect(screen.getByRole("button", { name: /核对开放搜索参数/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /用 TopPIC 搜库/ })).toBeInTheDocument();
  });

  it("语言切换与「更多」（清理历史）不在侧栏里", () => {
    renderSidebar();
    expect(screen.queryByTestId("lang-toggle")).toBeNull();
    expect(screen.queryByTestId("thread-menu")).toBeNull();
    expect(screen.queryByTestId("thread-menu-prune")).toBeNull();
  });

  it("点设置打开设置视图", async () => {
    renderSidebar();
    await userEvent.click(screen.getByRole("button", { name: "设置" }));
    expect(screen.getByRole("dialog", { name: "settings-stub" })).toBeInTheDocument();
  });

  it("点新建对话把 threadId 清空", async () => {
    const onUrlUpdate = renderSidebar();
    await userEvent.click(screen.getByTestId("sidebar-new-chat"));
    expect(onUrlUpdate).toHaveBeenCalled();
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).not.toContain("threadId");
  });
});

describe("移动抽屉（窄视口）", () => {
  it("新建对话、设置、清理历史齐全，触屏行高 44px，没有语言切换", () => {
    media.large = false;
    renderSidebar();
    expect(screen.queryByTestId("app-sidebar")).toBeNull();
    const drawer = screen.getByRole("dialog");
    expect(drawer).toHaveTextContent("MSRyzen");
    expect(screen.getByTestId("sidebar-new-chat").className).toContain("h-11");
    expect(screen.getByRole("button", { name: "设置" }).className).toContain("h-11");
    expect(screen.getByTestId("thread-menu-prune")).toHaveTextContent("清理历史记录");
    expect(screen.queryByTestId("lang-toggle")).toBeNull();
  });

  it("选中对话后抽屉关闭（chatHistoryOpen 写成 false）", async () => {
    media.large = false;
    const onUrlUpdate = renderSidebar("?threadId=t1&chatHistoryOpen=true");
    await userEvent.click(screen.getByRole("button", { name: /核对开放搜索参数/ }));
    const urls = onUrlUpdate.mock.calls.map((c) => c[0].queryString as string);
    expect(urls.some((q) => q.includes("chatHistoryOpen=false"))).toBe(true);
    expect(urls.some((q) => q.includes("threadId=t2"))).toBe(true);
  });
});

describe("项目分组：空项目、显示更多、移除", () => {
  const inWs = (id: string, ws: string | null, title: string, updated: string) => ({
    thread_id: id,
    updated_at: updated,
    workspace: ws,
    values: { messages: [{ type: "human", id: `m-${id}`, content: title }] },
  });

  it("登记过但没有对话的项目也显示，展开是「暂无对话」与新建按钮", () => {
    list.meta = { totals: { "": 2 }, projects: [{ path: "/data/空项目", added_at: "2026-10-01T00:00:00Z" }] };
    renderSidebar();
    const group = screen.getAllByTestId("project-group").find((g) => g.textContent?.includes("空项目"))!;
    expect(group).toHaveTextContent("暂无对话");
    expect(screen.getByTestId("project-empty-new-chat")).toHaveTextContent("新建对话");
    expect(screen.queryByTestId("project-show-more")).toBeNull();
  });

  it("后端还有未载入的对话时给「显示更多」，点击按该项目与已载入条数取下一页", async () => {
    list.threads = [inWs("a1", "/data/alpha", "第一条", "2026-10-02T10:00:00Z")];
    list.meta = { totals: { "/data/alpha": 12 }, projects: [] };
    renderSidebar("?threadId=a1");
    await userEvent.click(screen.getByTestId("project-show-more"));
    expect(list.loadMoreThreads).toHaveBeenCalledWith("/data/alpha", 1);
  });

  it("未分组同样可以显示更多（以 null 表示）；全部载入后不再显示", async () => {
    list.meta = { totals: { "": 5 }, projects: [] };
    renderSidebar();
    await userEvent.click(screen.getByTestId("project-show-more"));
    expect(list.loadMoreThreads).toHaveBeenCalledWith(null, 2);
    cleanup();
    list.meta = { totals: { "": 2 }, projects: [] };
    renderSidebar();
    expect(screen.queryByTestId("project-show-more")).toBeNull();
  });

  it("默认项目合并示例与无项目对话，并沿用无项目分页和折叠", async () => {
    list.threads = [
      inWs("demo", "/work/.studio-demo-workspaces/demo", "示例运行", "2026-11-11T00:00:00Z"),
      inWs("demo2", "/work/.studio-demo-workspaces/demo2", "另一个示例", "2026-11-10T00:00:00Z"),
      inWs("ordinary", null, "普通对话", "2026-11-12T00:00:00Z"),
      inWs("project", "/work/project", "项目对话", "2026-11-09T00:00:00Z"),
    ];
    list.meta = { totals: { "": 3 }, projects: [] };
    renderSidebar("?threadId=demo");
    const groups = screen.getAllByTestId(/^(project|ungrouped)-group$/);
    expect(groups).toHaveLength(2);
    expect(groups[0]).toHaveTextContent("项目对话");
    const group = groups[1];
    expect(group).toHaveTextContent("默认项目");
    expect(within(group).getByText("普通对话")).toBeVisible();
    expect(within(group).getByText("示例运行")).toBeVisible();
    expect(within(group).getByText("另一个示例")).toBeVisible();
    expect(group.textContent!.indexOf("普通对话")).toBeLessThan(group.textContent!.indexOf("示例运行"));
    expect(group.textContent!.indexOf("示例运行")).toBeLessThan(group.textContent!.indexOf("另一个示例"));
    await userEvent.click(within(group).getByTestId("project-show-more"));
    expect(list.loadMoreThreads).toHaveBeenCalledWith(null, 1);
    await userEvent.click(within(group).getByRole("button", { name: "展开或收起 默认项目" }));
    expect(within(group).queryByText("示例运行")).toBeNull();
    expect(JSON.parse(localStorage.getItem("td.collapsedProjects")!)).toContain("\u0000ungrouped");
  });

  it("「更多」菜单：空项目可从侧栏移除；有对话的项目该项禁用并说明原因", async () => {
    list.threads = [inWs("a1", "/data/alpha", "第一条", "2026-10-02T10:00:00Z")];
    list.meta = { totals: { "/data/alpha": 1 }, projects: [{ path: "/data/alpha", added_at: "2026-10-01T00:00:00Z" }, { path: "/data/空项目", added_at: "2026-10-01T00:00:00Z" }] };
    renderSidebar("?threadId=a1");
    await userEvent.click(screen.getByRole("button", { name: "alpha 的更多操作" }));
    const blocked = screen.getByTestId("project-remove");
    expect(blocked).toHaveTextContent("项目中仍有对话，无法移除");
    expect(blocked).toHaveAttribute("aria-disabled", "true");
    await userEvent.click(blocked);
    expect(list.removeProject).not.toHaveBeenCalled();
    await userEvent.keyboard("{Escape}");
    await userEvent.click(screen.getByRole("button", { name: "空项目 的更多操作" }));
    const ok = screen.getByTestId("project-remove");
    expect(ok).toHaveTextContent("不删除文件夹");
    await userEvent.click(ok);
    expect(list.removeProject).toHaveBeenCalledWith("/data/空项目");
  });

  it("抽屉（触屏）里不用浮层菜单：空项目直接给移除按钮，有对话的项目没有", async () => {
    media.large = false;
    list.threads = [inWs("a1", "/data/alpha", "第一条", "2026-10-02T10:00:00Z")];
    list.meta = { totals: { "/data/alpha": 1 }, projects: [{ path: "/data/空项目", added_at: "2026-10-01T00:00:00Z" }] };
    renderSidebar("?threadId=a1&chatHistoryOpen=true");
    expect(screen.queryByTestId("project-more")).toBeNull();
    const removes = screen.getAllByTestId("project-remove");
    expect(removes).toHaveLength(1);
    expect(removes[0]).toHaveAccessibleName("从侧栏移除: 空项目");
    await userEvent.click(removes[0]);
    expect(list.removeProject).toHaveBeenCalledWith("/data/空项目");
  });

  it("搜索时不列空项目，也不显示「显示更多」", async () => {
    list.meta = { totals: { "": 9 }, projects: [{ path: "/data/空项目", added_at: "2026-10-01T00:00:00Z" }] };
    renderSidebar();
    await userEvent.click(screen.getByTestId("sidebar-search"));
    await userEvent.type(screen.getByRole("searchbox", { name: "搜索对话" }), "toppic");
    expect(screen.queryByText("空项目")).toBeNull();
    expect(screen.queryByTestId("project-show-more")).toBeNull();
  });
});

describe("对话运行状态", () => {
  it("行右侧标出运行中、待批准、出错、有新结果，并带无障碍文本", () => {
    list.threads = [
      ...BASE_THREADS,
      { thread_id: "t3", values: { messages: [{ type: "human", id: "m3", content: "批准写入" }] } },
      { thread_id: "t4", values: { messages: [{ type: "human", id: "m4", content: "失败的搜索" }] } },
    ];
    activity.states = { t1: "running", t2: "unread", t3: "approval", t4: "error" };
    renderSidebar("?threadId=t9");
    const marks = screen.getAllByTestId("thread-activity");
    expect(marks.map((m) => m.getAttribute("aria-label")).sort()).toEqual(["出错", "待批准", "有新结果", "运行中"].sort());
    expect(screen.getByRole("button", { name: /用 TopPIC 搜库\s*运行中/ })).toBeInTheDocument();
    // 运行中的旋转尊重减弱动效
    expect(screen.getByRole("img", { name: "运行中" }).querySelector("svg")!.getAttribute("class")).toContain(
      "motion-reduce:animate-none",
    );
  });

  it("空闲的行不加标记", () => {
    renderSidebar();
    expect(screen.queryByTestId("thread-activity")).toBeNull();
  });

  it("折叠的组头汇总组内状态：运行中优先于新结果；展开时不显示汇总", async () => {
    const inWs = (id: string, title: string) => ({
      thread_id: id,
      workspace: "/data/alpha",
      values: { messages: [{ type: "human", id: `m-${id}`, content: title }] },
    });
    list.threads = [inWs("a1", "一"), inWs("a2", "二")];
    activity.states = { a1: "running" };
    activity.unread = new Set(["a2"]);
    renderSidebar("?threadId=zz");
    expect(screen.queryByTestId("group-activity")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "展开或收起 alpha" }));
    expect(screen.getByTestId("group-activity")).toHaveAttribute("aria-label", "组内有对话正在运行");
    // 组头按钮的名称里也读得到汇总
    expect(screen.getByRole("button", { name: "展开或收起 alpha · 组内有对话正在运行" })).toBeInTheDocument();
  });

  it("折叠组里只有未读结果（含出错）时显示小圆点", async () => {
    list.threads = [
      { thread_id: "b1", workspace: "/data/beta", values: { messages: [{ type: "human", id: "mb", content: "三" }] } },
    ];
    activity.states = { b1: "error" };
    activity.unread = new Set(["b1"]);
    renderSidebar("?threadId=zz");
    await userEvent.click(screen.getByRole("button", { name: "展开或收起 beta" }));
    expect(screen.getByTestId("group-activity")).toHaveAttribute("data-state", "unread");
  });

  it("空白新对话在侧栏显示可读默认名称而非 UUID，普通对话标题不变", () => {
    const uuid = "0795741c-a672-40e3-91ab-1234567890ab";
    list.threads = [
      { thread_id: uuid, values: {} },
      { thread_id: "t-named", values: { messages: [{ type: "human", id: "m1", content: "普通分析任务" }] } },
    ];
    renderSidebar("?threadId=other");
    expect(screen.getByText("新对话")).toBeInTheDocument();
    expect(screen.getByText("普通分析任务")).toBeInTheDocument();
    expect(screen.getByTestId("app-sidebar").textContent).not.toContain(uuid);
  });
});
