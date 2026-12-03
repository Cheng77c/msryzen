import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { Composer } from "./Composer";

vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: "ready", viewerReady: true }) }));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => ({ isLoading: false, setApprovalMode: vi.fn() }) }));
vi.mock("./useThreadGoal", () => ({ useThreadGoal: () => ({ goal: null }) }));
vi.mock("./GoalBar", () => ({ GoalBar: () => null }));
vi.mock("./PlanTray", () => ({ PlanTray: () => null }));
vi.mock("../workspace-badge", () => ({
  WorkspaceBadge: ({
    demoMode,
    onCreateWorkspace,
  }: {
    demoMode?: boolean | null;
    onCreateWorkspace?: () => Promise<void>;
  }) => (
    <div
      data-testid="workspace-badge-props"
      data-demo-mode={String(demoMode)}
      data-has-create={String(Boolean(onCreateWorkspace))}
    />
  ),
}));
vi.mock("../ContentBlocksPreview", () => ({ ContentBlocksPreview: () => null }));
vi.mock("../ms-file-preview", () => ({ MsFilePreview: () => null }));
vi.mock("../messages/approval/approval-form", () => ({ ApprovalForm: () => null }));
vi.mock("../ms-file-upload", () => ({ abortMsUpload: vi.fn(), MsFilePicker: () => null }));

function renderComposer(over: Record<string, unknown> = {}) {
  const props = {
    threadId: "t1",
    demoMode: true,
    threadConfig: {
      config: { thread_id: "t1", workspace: null, data_roots: [] },
      loading: false,
      error: null,
      isReady: false,
      setWorkspace: vi.fn(),
      createDemoWorkspace: vi.fn(async () => {}),
      addDataRoot: vi.fn(),
      refresh: vi.fn(),
    },
    chatStarted: false,
    input: "",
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
    handleSubmit: vi.fn(() => "sent"),
    handleCancel: vi.fn(),
    ...over,
  };
  return render(
    <LangProvider>
      <Composer {...(props as any)} />
    </LangProvider>,
  );
}

beforeEach(() => vi.clearAllMocks());
afterEach(cleanup);

describe("Composer demo mode before workspace exists", () => {
  it("disables upload button and prompts creating conversation workspace when demo thread has no workspace", () => {
    renderComposer({ demoMode: true, threadId: "t1" });
    const uploadButton = screen.getByRole("button", { name: "上传文件" }) as HTMLButtonElement;
    expect(uploadButton.disabled).toBe(true);
    expect(screen.getByText(/创建本次对话的工作区/)).toBeTruthy();

    // Hidden input must not dispatch upload when workspace does not exist.
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const input = screen.getByTestId("composer-upload-input") as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File(["data"], "sample.mzML")] } });
    expect(fetchMock).not.toHaveBeenCalled();
    vi.unstubAllGlobals();
  });

  it("passes demoMode and onCreateWorkspace to WorkspaceBadge when chatStarted without workspace", () => {
    renderComposer({ demoMode: true, threadId: "t1", chatStarted: true });
    const badge = screen.getByTestId("workspace-badge-props");
    expect(badge.getAttribute("data-demo-mode")).toBe("true");
    expect(badge.getAttribute("data-has-create")).toBe("true");
  });
});
