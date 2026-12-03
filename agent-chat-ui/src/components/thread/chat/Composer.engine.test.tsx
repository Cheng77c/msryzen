// 界面优先启动：分析引擎还没就绪时，输入框显示「正在准备分析引擎…」，发送不可用（回车也发不出去）；
// 就绪后自动恢复。引擎启动失败时给出说明，仍不可发送。
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Composer } from "./Composer";

const engine = vi.hoisted(() => ({ state: "waiting" as "checking" | "waiting" | "failed" | "ready" }));
vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: engine.state, viewerReady: true }) }));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => ({ isLoading: false, setApprovalMode: vi.fn() }) }));
vi.mock("./useThreadGoal", () => ({ useThreadGoal: () => ({ goal: null }) }));
vi.mock("./GoalBar", () => ({ GoalBar: () => null }));
vi.mock("./PlanTray", () => ({ PlanTray: () => null }));
vi.mock("../workspace-badge", () => ({ WorkspaceBadge: () => null }));
vi.mock("../ContentBlocksPreview", () => ({ ContentBlocksPreview: () => null }));
vi.mock("../ms-file-preview", () => ({ MsFilePreview: () => null }));
vi.mock("../messages/approval/approval-form", () => ({ ApprovalForm: () => null }));
vi.mock("../ms-file-upload", () => ({ abortMsUpload: vi.fn(), MsFilePicker: () => null }));

const handleSubmit = vi.fn(() => "sent");

function renderComposer() {
  const props = {
    threadId: null,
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
    hideToolCalls: false,
    setHideToolCalls: vi.fn(),
    dock: { open: false, activeId: "workbench", toggleTab: vi.fn() },
    runningBadgeCount: 0,
    handleSubmit,
    handleCancel: vi.fn(),
  };
  return render(<Composer {...(props as any)} />);
}

beforeEach(() => vi.clearAllMocks());
afterEach(cleanup);

describe("Composer 在分析引擎启动期间", () => {
  it("等待中：占位文字为「正在准备分析引擎…」，发送按钮禁用，提交（回车）不会发出", () => {
    engine.state = "waiting";
    renderComposer();
    expect(screen.getByPlaceholderText("正在准备分析引擎…")).toBeTruthy();
    expect((screen.getByTestId("composer-send") as HTMLButtonElement).disabled).toBe(true);
    fireEvent.submit(screen.getByTestId("composer-send").closest("form")!);
    expect(handleSubmit).not.toHaveBeenCalled();
  });

  it("启动失败：给出说明，仍不能发送", () => {
    engine.state = "failed";
    renderComposer();
    expect(screen.getByPlaceholderText("分析引擎未能启动，请按提示重新启动")).toBeTruthy();
    expect((screen.getByTestId("composer-send") as HTMLButtonElement).disabled).toBe(true);
  });

  it("就绪：恢复为平常的占位文字，可以发送", () => {
    engine.state = "ready";
    renderComposer();
    expect(screen.getByPlaceholderText("向 MSRyzen 发送消息")).toBeTruthy();
    expect((screen.getByTestId("composer-send") as HTMLButtonElement).disabled).toBe(false);
    fireEvent.submit(screen.getByTestId("composer-send").closest("form")!);
    expect(handleSubmit).toHaveBeenCalledTimes(1);
  });
});
