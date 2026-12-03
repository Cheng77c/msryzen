// 输入框（设计稿 §12）：控件行 `[+] [工作区：名称] … [模型] [发送 / 停止]`，模型选择在右下角（参照 Codex）。
// 「+」菜单三组：添加（添加文件、切换工作区）/ 会话选项（审批模式 › 子菜单、目标模式；隐藏工具调用开关已按 master 决定移除）/
// 面板（工作台、研究，运行数徽标在菜单项上）。引导教程的四个锚点（workspace-badge、chat-input、
// approval-toggle、tree-panel-toggle）不能丢——后两个在菜单项上，教程发事件让菜单打开。
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { Composer } from "./Composer";

const stream = vi.hoisted(() => ({
  isLoading: false,
  setApprovalMode: vi.fn(),
}));
const goalHook = vi.hoisted(() => ({ goal: null as { status: string } | null }));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));
vi.mock("./useThreadGoal", () => ({ useThreadGoal: () => goalHook }));
vi.mock("./GoalBar", () => ({ GoalBar: () => null }));
vi.mock("./PlanTray", () => ({ PlanTray: () => null }));
const badge = vi.hoisted(() => ({ requests: [] as number[] }));
vi.mock("../workspace-badge", () => ({
  WorkspaceBadge: ({ openRequest }: { openRequest?: number }) => {
    badge.requests.push(openRequest ?? 0);
    return <div data-testid="ws-badge" data-onboarding-id="workspace-badge" />;
  },
}));
vi.mock("../ContentBlocksPreview", () => ({ ContentBlocksPreview: () => null }));
vi.mock("../ms-file-preview", () => ({ MsFilePreview: () => null }));
vi.mock("../messages/approval/approval-form", () => ({ ApprovalForm: () => null }));
vi.mock("../ms-file-upload", () => ({
  abortMsUpload: vi.fn(),
  MsFilePicker: ({ open }: { open: boolean }) => (open ? <div data-testid="file-picker" /> : null),
}));

const handleSubmit = vi.fn(() => "sent");
const handleCancel = vi.fn();
const toggleTab = vi.fn();

const noWorkspace = { config: { workspace: null }, setWorkspace: vi.fn(), addDataRoot: vi.fn(), isReady: false };

function renderComposer(over: Record<string, unknown> = {}) {
  const props = {
    threadId: "t1",
    threadConfig: { config: { workspace: "/ws/x" }, setWorkspace: vi.fn(), addDataRoot: vi.fn(), isReady: true },
    chatStarted: false,
    input: "你好",
    citedFiles: [],
    removeCited: vi.fn(),
    setInput: vi.fn(),
    skillPicker: { menu: null, textareaRef: { current: null }, onCaretChange: vi.fn(), handleKeyDown: () => false },
    contentBlocks: [],
    removeBlock: vi.fn(),
    dropRef: { current: null },
    dragOver: false,
    handlePaste: vi.fn(),
    msFiles: [],
    setMsFiles: vi.fn(),
    hiddenContext: null,
    setHiddenContext: vi.fn(),
    approvalInterrupt: null,
    isInteractiveMode: false,
    dock: { open: false, activeId: "workbench", toggleTab },
    runningBadgeCount: 0,
    handleSubmit,
    handleCancel,
    ...over,
  };
  return render(<LangProvider><Composer {...(props as any)} /></LangProvider>);
}

beforeEach(() => {
  stream.isLoading = false;
  goalHook.goal = null;
  badge.requests = [];
  vi.clearAllMocks();
});
afterEach(() => { cleanup(); window.localStorage.clear(); vi.unstubAllGlobals(); });

const openMenu = () => userEvent.click(screen.getByRole("button", { name: "添加内容与选项" }));

describe("Composer 控件行", () => {
  it("控件行是「+」、右下角的模型选择与发送；项目、审批、工作台、研究都不在行里", () => {
    const { container } = renderComposer({ chatStarted: true });
    expect(screen.getByRole("button", { name: "添加内容与选项" })).toBeInTheDocument();
    // 项目由侧栏和首页选择负责，输入框里不再显示
    expect(screen.queryByTestId("ws-badge")).toBeNull();
    expect(screen.getByRole("button", { name: "发送" })).toBeInTheDocument();
    expect(screen.queryByTestId("approval-chip")).toBeNull();
    expect(screen.queryByTestId("model-picker")).toBeNull();
    expect(screen.queryByRole("button", { name: "工作台" })).toBeNull();
    expect(screen.queryByRole("button", { name: "AutoSearch" })).toBeNull();
    // 输入框外框是 28px 大圆角
    expect(container.querySelector('[data-onboarding-id="chat-input"]')!.className).toContain("rounded-[28px]");
  });

  it("引导教程的四个锚点各有且仅有一个（菜单项上的两个在菜单打开后出现）", async () => {
    // 已有项目时输入框里没有项目入口；没有项目的旧对话才留一个补选入口（锚点各一个）
    const { container } = renderComposer({ chatStarted: true, threadConfig: noWorkspace });
    const count = (id: string) => container.ownerDocument.querySelectorAll(`[data-onboarding-id="${id}"]`).length;
    expect(count("chat-input")).toBe(1);
    expect(count("workspace-badge")).toBe(1);
    expect(count("approval-toggle")).toBe(0);
    await openMenu();
    expect(count("approval-toggle")).toBe(1);
    expect(count("tree-panel-toggle")).toBe(1);
    expect(screen.getByRole("menuitem", { name: /审批模式/ })).toHaveAttribute("data-onboarding-id", "approval-toggle");
    expect(screen.getByRole("menuitem", { name: /工作台/ })).toHaveAttribute("data-onboarding-id", "tree-panel-toggle");
  });

  it("发送是圆形按钮（有可读名称）；空输入时禁用；运行中变成「停止」", async () => {
    const { rerender } = renderComposer();
    const send = screen.getByRole("button", { name: "发送" });
    expect(send.className).toContain("rounded-full");
    expect(send).toBeEnabled();
    await userEvent.click(send);
    expect(handleSubmit).toHaveBeenCalled();
    cleanup();
    renderComposer({ input: "" });
    expect(screen.getByRole("button", { name: "发送" })).toBeDisabled();
    cleanup();
    stream.isLoading = true;
    renderComposer();
    await userEvent.click(screen.getByRole("button", { name: "停止" }));
    expect(handleCancel).toHaveBeenCalled();
    void rerender;
  });
});

describe("「+」菜单", () => {
  it("三组：添加 / 会话选项 / 面板，各项都在", async () => {
    renderComposer({ chatStarted: true });
    await openMenu();
    const menu = screen.getByRole("menu", { name: "添加内容与选项" });
    for (const group of ["添加", "会话选项", "面板"]) expect(menu).toHaveTextContent(group);
    expect(screen.getByRole("menuitem", { name: /添加数据目录/ })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: /切换项目/ })).toBeNull();
    expect(screen.getByRole("menuitem", { name: /审批模式/ })).toBeInTheDocument();
    expect(screen.getByRole("menuitemcheckbox", { name: /目标模式/ })).toBeInTheDocument();
    expect(screen.queryByRole("menuitemcheckbox", { name: /隐藏工具调用/ })).toBeNull();
    expect(screen.getByRole("menuitem", { name: /工作台/ })).toBeInTheDocument();
    expect(screen.getByRole("menuitem", { name: "AutoSearch" })).toBeInTheDocument();
  });

  it("添加数据目录打开目录选择器", async () => {
    renderComposer();
    await openMenu();
    await userEvent.click(screen.getByRole("menuitem", { name: /添加数据目录/ }));
    expect(screen.getByTestId("file-picker")).toBeInTheDocument();
  });

  it("没有项目的旧对话：菜单里的「切换项目」向补选入口发出打开请求", async () => {
    renderComposer({ chatStarted: true, threadConfig: noWorkspace });
    const before = Math.max(...badge.requests);
    await openMenu();
    await userEvent.click(screen.getByRole("menuitem", { name: /切换项目/ }));
    expect(Math.max(...badge.requests)).toBeGreaterThan(before);
  });

  it("对话开始前工作区由首页的项目选择负责：输入框里没有工作区 chip，菜单里也没有「切换工作区」", async () => {
    renderComposer({ chatStarted: false });
    expect(screen.queryByTestId("ws-badge")).toBeNull();
    await openMenu();
    expect(screen.queryByRole("menuitem", { name: /切换项目/ })).toBeNull();
  });

  it("没有线程时不出现「切换工作区」（工作区 chip 也不渲染）", async () => {
    renderComposer({ threadId: null });
    await openMenu();
    expect(screen.queryByRole("menuitem", { name: /切换项目/ })).toBeNull();
    expect(screen.queryByTestId("ws-badge")).toBeNull();
  });

  it("目标模式：开启后控件行出现「目标模式」chip，点 chip 关闭；随消息发出的逻辑不变", async () => {
    renderComposer();
    await openMenu();
    await userEvent.click(screen.getByRole("menuitemcheckbox", { name: /目标模式/ }));
    await userEvent.keyboard("{Escape}");
    const chip = screen.getByTestId("goal-chip");
    expect(chip).toHaveTextContent("目标模式");
    await userEvent.click(chip);
    expect(screen.queryByTestId("goal-chip")).toBeNull();
    // 再开一次并发送：objective 带上输入
    await openMenu();
    await userEvent.click(screen.getByRole("menuitemcheckbox", { name: /目标模式/ }));
    await userEvent.keyboard("{Escape}");
    await userEvent.click(screen.getByRole("button", { name: "发送" }));
    expect(handleSubmit).toHaveBeenCalledWith(expect.anything(), { goalObjective: "你好" });
  });

  it("目标处于 waiting_user 或 budget_paused 时禁用目标模式开关", async () => {
    for (const status of ["waiting_user", "budget_paused"]) {
      goalHook.goal = { status };
      const { unmount } = renderComposer();
      await openMenu();
      const item = screen.getByTestId("goal-toggle");
      expect(item).toHaveAttribute("aria-disabled", "true");
      expect(item).toHaveTextContent("本对话已有进行中的目标");
      unmount();
    }
  });

  it("面板：工作台 / 研究仍打开对应的右栏标签（已在该标签则关坞的语义由 toggleTab 承担）", async () => {
    renderComposer();
    await openMenu();
    await userEvent.click(screen.getByRole("menuitem", { name: /工作台/ }));
    expect(toggleTab).toHaveBeenCalledWith("workbench");
    await openMenu();
    await userEvent.click(screen.getByRole("menuitem", { name: "AutoSearch" }));
    expect(toggleTab).toHaveBeenCalledWith("research");
  });

  it("工作台菜单项上带运行数徽标；坞开着且在该标签时显示「已打开」", async () => {
    renderComposer({ runningBadgeCount: 3, dock: { open: true, activeId: "workbench", toggleTab } });
    await openMenu();
    expect(screen.getByLabelText("3 个任务运行中")).toHaveTextContent("3");
    expect(screen.getByRole("menuitem", { name: /工作台/ })).toHaveTextContent("已打开");
    expect(screen.getByRole("menuitem", { name: "AutoSearch" })).not.toHaveTextContent("已打开");
  });
});

describe("审批模式子菜单", () => {
  it("行上显示当前值；点开进入子视图（逐项确认 / 自动执行），选中项带 aria-checked", async () => {
    renderComposer({ isInteractiveMode: true });
    await openMenu();
    const row = screen.getByRole("menuitem", { name: /审批模式/ });
    expect(row).toHaveTextContent("逐项确认");
    expect(row).toHaveAttribute("aria-haspopup", "menu");
    await userEvent.click(row);
    expect(screen.getByRole("menuitemradio", { name: /逐项确认/ })).toHaveAttribute("aria-checked", "true");
    expect(screen.getByRole("menuitemradio", { name: /自动执行/ })).toHaveAttribute("aria-checked", "false");
    // 返回上一层
    await userEvent.click(screen.getByTestId("menu-back"));
    expect(screen.getByRole("menuitem", { name: /审批模式/ })).toBeInTheDocument();
  });

  it("键盘：右方向键进入、左方向键返回", async () => {
    renderComposer();
    await openMenu();
    const row = screen.getByRole("menuitem", { name: /审批模式/ });
    row.focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(screen.getByRole("menuitemradio", { name: /自动执行/ })).toBeInTheDocument();
    await userEvent.keyboard("{ArrowLeft}");
    expect(screen.getByRole("menuitem", { name: /审批模式/ })).toBeInTheDocument();
  });

  it("选另一项调用 setApprovalMode 并关闭菜单", async () => {
    renderComposer({ isInteractiveMode: false });
    await openMenu();
    expect(screen.getByRole("menuitem", { name: /审批模式/ })).toHaveTextContent("自动执行");
    await userEvent.click(screen.getByRole("menuitem", { name: /审批模式/ }));
    await userEvent.click(screen.getByRole("menuitemradio", { name: /逐项确认/ }));
    expect(stream.setApprovalMode).toHaveBeenCalledWith("interactive");
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("本轮运行中不能改审批模式（菜单项禁用）", async () => {
    stream.isLoading = true;
    renderComposer();
    await openMenu();
    expect(screen.getByRole("menuitem", { name: /审批模式/ })).toHaveAttribute("aria-disabled", "true");
  });
});


describe("上传文件入口", () => {
  it("普通部署未选择工作区时禁用上传并说明原因", () => {
    renderComposer({ demoMode: false, threadId: "t1", threadConfig: noWorkspace });
    expect(screen.getByRole("button", { name: "上传文件" })).toBeDisabled();
    expect(screen.getByText("选择工作区后可上传文件")).toBeInTheDocument();
  });
  it("普通部署和有会话的演示部署显示上传按钮", () => {
    renderComposer({ demoMode: false });
    expect(screen.getByRole("button", { name: "上传文件" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "上传文件" }).className).toContain("focus-visible:ring");
    cleanup();
    renderComposer({ demoMode: true, threadId: "demo-thread" });
    expect(screen.getByRole("button", { name: "上传文件" })).toBeEnabled();
  });
  it("演示部署在会话开始前禁用上传并说明原因", () => {
    renderComposer({ demoMode: true, threadId: null });
    expect(screen.getByRole("button", { name: "上传文件" })).toBeDisabled();
    expect(screen.getByText("开始会话后可上传文件")).toBeInTheDocument();
  });
  it("选择文件后使用会话 ID 上传并展示服务端错误", async () => {
    const setMsFiles = vi.fn();
    const fetchMock = vi.fn().mockResolvedValue({ ok: false, status: 413,
      json: async () => ({ error: "单个文件超出上限 / File exceeds limit" }) });
    vi.stubGlobal("fetch", fetchMock);
    renderComposer({ demoMode: true, threadId: "demo-thread", setMsFiles });
    await userEvent.click(screen.getByRole("button", { name: "上传文件" }));
    fireEvent.change(screen.getByTestId("composer-upload-input"), {
      target: { files: [new File(["abc"], "sample.fasta")] },
    });
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(String(fetchMock.mock.calls[0][0])).toContain("thread_id=demo-thread");
    const form = fetchMock.mock.calls[0][1].body as FormData;
    expect(form.get("totalSize")).toBe("3");
    expect(form.get("chunk")).toBe("0");
    await waitFor(() => {
      const state = setMsFiles.mock.calls.reduce((value, [update]) => typeof update === "function" ? update(value) : update, []);
      expect(JSON.stringify(state)).toContain("单个文件超出上限");
    });
    vi.unstubAllGlobals();
  });
});


it("显示英文上传按钮与无会话说明", async () => {
  window.localStorage.setItem("td.lang", "en");
  renderComposer({ demoMode: true, threadId: null });
  expect(await screen.findByRole("button", { name: "Upload files" })).toBeDisabled();
  expect(screen.getByText("Start a session before uploading files")).toBeInTheDocument();
});


it("支持键盘打开多文件选择器", async () => {
  renderComposer();
  const button = screen.getByRole("button", { name: "上传文件" });
  const picker = screen.getByTestId("composer-upload-input") as HTMLInputElement;
  const click = vi.spyOn(picker, "click");
  expect(picker.multiple).toBe(true);
  button.focus();
  await userEvent.keyboard("{Enter}");
  expect(click).toHaveBeenCalled();
});


describe("等待批准卡期间禁止切换审批模式 (P1-3)", () => {
  it("approvalInterrupt 存在时禁用审批模式入口并展示提示，不打开子菜单也不调用 setApprovalMode", async () => {
    renderComposer({
      approvalInterrupt: { value: { type: "params_review", approval_id: "ap-1" } },
      isInteractiveMode: true,
    });
    await openMenu();
    const item = screen.getByRole("menuitem", { name: /审批模式/ });
    expect(item).toHaveAttribute("aria-disabled", "true");
    expect(item).toHaveAttribute("title", "有待确认的批准请求，请先批准或拒绝");
    await userEvent.click(item);
    expect(screen.queryByRole("menuitemradio", { name: /自动执行/ })).toBeNull();
    expect(stream.setApprovalMode).not.toHaveBeenCalled();
  });

  it("英文环境下显示对应的待批准禁用提示", async () => {
    window.localStorage.setItem("td.lang", "en");
    renderComposer({
      approvalInterrupt: { value: { type: "params_review", approval_id: "ap-1" } },
      isInteractiveMode: true,
    });
    await userEvent.click(screen.getByRole("button", { name: "Add content and options" }));
    const item = screen.getByRole("menuitem", { name: /Approval mode/ });
    expect(item).toHaveAttribute("aria-disabled", "true");
    expect(item).toHaveAttribute("title", "Resolve the pending approval before switching mode");
    expect(item).toHaveTextContent("Resolve the pending approval before switching mode");
  });

  it("任务运行中（isLoading）时审批模式菜单置灰并展示可见禁用说明（中英文），空闲时正常可用", async () => {
    stream.isLoading = true;
    renderComposer({ isInteractiveMode: false });
    await openMenu();
    const item = screen.getByRole("menuitem", { name: /审批模式/ });
    expect(item).toHaveAttribute("aria-disabled", "true");
    expect(item).toHaveAttribute("title", "运行中，请等待本轮结束");
    expect(item).toHaveTextContent("运行中，请等待本轮结束");
    await userEvent.click(item);
    expect(stream.setApprovalMode).not.toHaveBeenCalled();

    cleanup();
    window.localStorage.setItem("td.lang", "en");
    stream.isLoading = true;
    renderComposer({ isInteractiveMode: false });
    await userEvent.click(screen.getByRole("button", { name: "Add content and options" }));
    const enItem = screen.getByRole("menuitem", { name: /Approval mode/ });
    expect(enItem).toHaveAttribute("aria-disabled", "true");
    expect(enItem).toHaveAttribute("title", "Running — wait for the turn to finish");
    expect(enItem).toHaveTextContent("Running — wait for the turn to finish");

    // Idle equivalence: no disabled state, no blocked hint.
    cleanup();
    window.localStorage.removeItem("td.lang");
    stream.isLoading = false;
    renderComposer({ isInteractiveMode: false });
    await openMenu();
    const idleItem = screen.getByRole("menuitem", { name: /审批模式/ });
    expect(idleItem).not.toHaveAttribute("aria-disabled");
    expect(idleItem).not.toHaveAttribute("title");
    expect(idleItem).not.toHaveTextContent("运行中，请等待本轮结束");
  });
});

describe("有待处理的审批时禁止发送新消息", () => {
  const pending = { value: { type: "params_review", approval_id: "ap-1" } };

  it("输入框与发送按钮禁用并展示书面提示，处理完后立即恢复", () => {
    renderComposer({ approvalInterrupt: pending });
    const box = screen.getByRole("textbox");
    expect(box).toBeDisabled();
    expect(box).toHaveAttribute("placeholder", "请先处理上方的审批请求");
    expect(screen.getByRole("button", { name: "发送" })).toBeDisabled();

    // 审批已处理：approvalInterrupt 变为 null
    cleanup();
    renderComposer({ approvalInterrupt: null });
    expect(screen.getByRole("textbox")).toBeEnabled();
    expect(screen.getByRole("textbox")).toHaveAttribute("placeholder", "向 MSRyzen 发送消息");
    expect(screen.getByRole("button", { name: "发送" })).toBeEnabled();
  });

  it("英文界面使用对应英文提示", () => {
    window.localStorage.setItem("td.lang", "en");
    renderComposer({ approvalInterrupt: pending });
    expect(screen.getByRole("textbox")).toHaveAttribute("placeholder", "Resolve the approval request above first");
  });

  it("运行中仍显示可用的停止按钮", () => {
    stream.isLoading = true;
    renderComposer({ approvalInterrupt: pending });
    expect(screen.getByTestId("composer-stop")).toBeEnabled();
  });
});
