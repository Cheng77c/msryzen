// 线程 id 预先铸好，SDK 不触发 onThreadId：第一条消息发出时由 useChatSubmit 让侧栏出现该对话。
import { act, cleanup, render, renderHook, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { Composer } from "./Composer";
import { useChatSubmit } from "./useChatSubmit";

const stream = vi.hoisted(() => ({
  messages: [] as unknown[],
  submit: vi.fn(),
  isLoading: false,
  setApprovalMode: vi.fn(),
}));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));
const surfaceThread = vi.hoisted(() => vi.fn());
vi.mock("@/providers/Thread", () => ({ useThreads: () => ({ surfaceThread }) }));
vi.mock("sonner", () => ({ toast: { error: vi.fn() } }));
vi.mock("./useThreadGoal", () => ({ useThreadGoal: () => ({ goal: null }) }));
vi.mock("./GoalBar", () => ({ GoalBar: () => null }));
vi.mock("./PlanTray", () => ({ PlanTray: () => null }));
vi.mock("./AttentionCard", () => ({ AttentionCard: () => null }));
vi.mock("./TokenMeter", () => ({ TokenMeter: () => null }));
vi.mock("../workspace-badge", () => ({ WorkspaceBadge: () => null }));
vi.mock("../ContentBlocksPreview", () => ({ ContentBlocksPreview: () => null }));
vi.mock("../ms-file-preview", () => ({ MsFilePreview: () => null }));
vi.mock("../messages/approval/approval-form", () => ({ ApprovalForm: () => null }));
vi.mock("../ms-file-upload", () => ({ abortMsUpload: vi.fn(), MsFilePicker: () => null }));

function submit(threadId: string | null, workspace: string | null) {
  const { result } = renderHook(() =>
    useChatSubmit({
      threadId,
      workspaceReady: true,
      workspace,
      input: "比对 TopPIC 结果",
      setInput: () => {},
      contentBlocks: [],
      setContentBlocks: () => {},
      msFiles: [],
      setMsFiles: () => {},
      hiddenContext: null,
      setHiddenContext: () => {},
      artifactContext: {},
      resolvedApprovalMode: "auto",
      hasUserSubmittedRef: { current: false },
    }),
  );
  return result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
}

beforeEach(() => {
  stream.messages = [];
  stream.submit.mockClear();
  surfaceThread.mockClear();
});

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

describe("第一条消息后侧栏出现对话", () => {
  it("空对话发出第一条消息：带消息（作标题）与工作区（定分组）通知列表", () => {
    const id = submit("t-new", "/data/p");
    expect(stream.submit).toHaveBeenCalledTimes(1);
    expect(surfaceThread).toHaveBeenCalledTimes(1);
    const [tid, seed] = surfaceThread.mock.calls[0];
    expect(tid).toBe("t-new");
    expect(seed.workspace).toBe("/data/p");
    expect(seed.message).toMatchObject({ id, type: "human" });
    expect(JSON.stringify(seed.message.content)).toContain("比对 TopPIC 结果");
    const sent = stream.submit.mock.calls[0][0].messages[0] as {
      additional_kwargs?: Record<string, unknown>;
    };
    expect(sent.additional_kwargs?.display_text).toBeUndefined();
    expect(seed.message.additional_kwargs?.display_text).toBeUndefined();
  });

  it("已有消息的对话再发消息不再通知", () => {
    stream.messages = [{ id: "old", type: "human", content: "之前的" }];
    submit("t-old", null);
    expect(stream.submit).toHaveBeenCalledTimes(1);
    expect(surfaceThread).not.toHaveBeenCalled();
  });
});

describe("未选项目时发送", () => {
  it("不发出消息，并给出书面提示", async () => {
    const { toast } = await import("sonner");
    const { result } = renderHook(() =>
      useChatSubmit({
        threadId: "t-new", workspaceReady: false, workspace: null, input: "你好", setInput: () => {},
        contentBlocks: [], setContentBlocks: () => {}, msFiles: [], setMsFiles: () => {},
        hiddenContext: null, setHiddenContext: () => {}, artifactContext: {},
        resolvedApprovalMode: "auto", hasUserSubmittedRef: { current: false },
      }),
    );
    expect(result.current.handleSubmit({ preventDefault() {} } as React.FormEvent)).toBeNull();
    expect(stream.submit).not.toHaveBeenCalled();
    expect(toast.error).toHaveBeenCalledWith("请先为本次对话选择项目。", expect.anything());
  });
});

describe("demo deployment: no workspace yet", () => {
  function demoHook(createWorkspace: () => Promise<void>) {
    return renderHook(() =>
      useChatSubmit({
        threadId: "t-demo", workspaceReady: false, createWorkspace, workspace: null, input: "What can you do?",
        setInput: () => {}, contentBlocks: [], setContentBlocks: () => {}, msFiles: [], setMsFiles: () => {},
        hiddenContext: null, setHiddenContext: () => {}, artifactContext: {},
        resolvedApprovalMode: "auto", hasUserSubmittedRef: { current: false },
      } as Parameters<typeof useChatSubmit>[0] & { createWorkspace?: (() => Promise<void>) | null }),
    );
  }

  it("creates the conversation's own workspace first, then sends the same message", async () => {
    let finish: () => void = () => {};
    const createWorkspace = vi.fn(() => new Promise<void>((resolve) => { finish = resolve; }));
    const { result } = demoHook(createWorkspace);
    const id = result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
    expect(id).toEqual(expect.any(String));
    expect(createWorkspace).toHaveBeenCalledTimes(1);
    expect(stream.submit).not.toHaveBeenCalled();
    // A second Enter while the workspace is being created sends nothing more.
    expect(result.current.handleSubmit({ preventDefault() {} } as React.FormEvent)).toBeNull();
    expect(createWorkspace).toHaveBeenCalledTimes(1);
    finish();
    await vi.waitFor(() => expect(stream.submit).toHaveBeenCalledTimes(1));
    const sent = stream.submit.mock.calls[0][0].messages.at(-1);
    expect(sent).toMatchObject({ id, type: "human" });
    expect(JSON.stringify(sent.content)).toContain("What can you do?");
  });

  it("sends nothing and says why when the workspace cannot be created", async () => {
    const { toast } = await import("sonner");
    (toast.error as ReturnType<typeof vi.fn>).mockClear();
    const failure = Object.assign(new Error("rate"), { code: "DEMO_WORKSPACE_RATE_LIMIT" });
    const { result } = demoHook(() => Promise.reject(failure));
    result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
    await vi.waitFor(() => expect(toast.error).toHaveBeenCalledTimes(1));
    expect(stream.submit).not.toHaveBeenCalled();
    expect((toast.error as ReturnType<typeof vi.fn>).mock.calls[0][1].description)
      .toBe("当前来源创建工作区过于频繁，请稍后再试。");
  });

  it("does not send or clear the draft when switching conversations during workspace creation", async () => {
    let finishFirst: () => void = () => {};
    const createFirst = vi.fn(() => new Promise<void>((resolve) => { finishFirst = resolve; }));
    const setInput = vi.fn();
    const setContentBlocks = vi.fn();
    const setMsFiles = vi.fn();
    const { result, rerender } = renderHook(
      ({ threadId, workspaceReady, workspace, input }: {
        threadId: string;
        workspaceReady: boolean;
        workspace: string | null;
        input: string;
      }) =>
        useChatSubmit({
          threadId,
          workspaceReady,
          createWorkspace: createFirst,
          workspace,
          input,
          setInput,
          contentBlocks: [],
          setContentBlocks,
          msFiles: [],
          setMsFiles,
          hiddenContext: null,
          setHiddenContext: () => {},
          artifactContext: {},
          resolvedApprovalMode: "auto",
          hasUserSubmittedRef: { current: false },
        }),
      { initialProps: { threadId: "t-1", workspaceReady: false, workspace: null as string | null, input: "draft-1" } },
    );
    const id = result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
    expect(id).toEqual(expect.any(String));
    rerender({ threadId: "t-2", workspaceReady: true, workspace: "/w/t2", input: "draft-2" });
    await act(async () => {
      finishFirst();
      await Promise.resolve();
    });
    expect(stream.submit).not.toHaveBeenCalled();
    expect(surfaceThread).not.toHaveBeenCalled();
    expect(setInput).not.toHaveBeenCalled();
    expect(setContentBlocks).not.toHaveBeenCalled();
    expect(setMsFiles).not.toHaveBeenCalled();
  });

  it("locks workspace creation per conversation so two conversations can create workspaces concurrently", async () => {
    let finishOne: () => void = () => {};
    let finishTwo: () => void = () => {};
    const createOne = vi.fn(() => new Promise<void>((resolve) => { finishOne = resolve; }));
    const createTwo = vi.fn(() => new Promise<void>((resolve) => { finishTwo = resolve; }));
    const { result, rerender } = renderHook(
      ({ threadId, createWorkspace, input }: {
        threadId: string;
        createWorkspace: () => Promise<void>;
        input: string;
      }) =>
        useChatSubmit({
          threadId,
          workspaceReady: false,
          createWorkspace,
          workspace: null,
          input,
          setInput: () => {},
          contentBlocks: [],
          setContentBlocks: () => {},
          msFiles: [],
          setMsFiles: () => {},
          hiddenContext: null,
          setHiddenContext: () => {},
          artifactContext: {},
          resolvedApprovalMode: "auto",
          hasUserSubmittedRef: { current: false },
        }),
      { initialProps: { threadId: "t-1", createWorkspace: createOne, input: "msg-1" } },
    );

    const id1 = result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
    expect(id1).toEqual(expect.any(String));
    expect(createOne).toHaveBeenCalledTimes(1);

    rerender({ threadId: "t-2", createWorkspace: createTwo, input: "msg-2" });
    const id2 = result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
    expect(id2).toEqual(expect.any(String));
    expect(createTwo).toHaveBeenCalledTimes(1);
    // Duplicate submit on t-2 while t-2 is creating is still blocked.
    expect(result.current.handleSubmit({ preventDefault() {} } as React.FormEvent)).toBeNull();

    await act(async () => {
      finishTwo();
      await Promise.resolve();
    });
    await vi.waitFor(() => expect(stream.submit).toHaveBeenCalledTimes(1));
    expect(stream.submit.mock.calls[0][0].messages[0]).toMatchObject({ id: id2, type: "human" });

    // Late resolution of t-1 must not send into t-2.
    await act(async () => {
      finishOne();
      await Promise.resolve();
    });
    expect(stream.submit).toHaveBeenCalledTimes(1);
  });

  it("passes the updated workspace to surfaceThread instead of stale null", async () => {
    let finish: () => void = () => {};
    const createWorkspace = vi.fn(() => new Promise<void>((resolve) => { finish = resolve; }));
    const { result, rerender } = renderHook(
      ({ workspaceReady, workspace }: { workspaceReady: boolean; workspace: string | null }) =>
        useChatSubmit({
          threadId: "t-demo",
          workspaceReady,
          createWorkspace,
          workspace,
          input: "Start demo",
          setInput: () => {},
          contentBlocks: [],
          setContentBlocks: () => {},
          msFiles: [],
          setMsFiles: () => {},
          hiddenContext: null,
          setHiddenContext: () => {},
          artifactContext: {},
          resolvedApprovalMode: "auto",
          hasUserSubmittedRef: { current: false },
        }),
      { initialProps: { workspaceReady: false, workspace: null as string | null } },
    );
    result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
    rerender({ workspaceReady: true, workspace: "/w/demo-1" });
    await act(async () => {
      finish();
      await Promise.resolve();
    });
    await vi.waitFor(() => expect(surfaceThread).toHaveBeenCalledTimes(1));
    expect(surfaceThread).toHaveBeenCalledWith(
      "t-demo",
      expect.objectContaining({ workspace: "/w/demo-1" }),
    );
  });

  it("keeps goal mode armed in Composer when demo workspace creation fails and clears it after send succeeds", async () => {
    const { toast } = await import("sonner");
    (toast.error as ReturnType<typeof vi.fn>).mockClear();
    let shouldFail = true;
    function Harness() {
      const [input, setInput] = useState("Run search");
      const [workspaceReady, setWorkspaceReady] = useState(false);
      const [workspace, setWorkspace] = useState<string | null>(null);
      const createDemoWorkspace = async () => {
        if (shouldFail) throw Object.assign(new Error("rate"), { code: "DEMO_WORKSPACE_RATE_LIMIT" });
        setWorkspaceReady(true);
        setWorkspace("/w/t-goal");
      };
      const chatSubmit = useChatSubmit({
        threadId: "t-goal",
        workspaceReady,
        createWorkspace: createDemoWorkspace,
        workspace,
        input,
        setInput,
        contentBlocks: [],
        setContentBlocks: () => {},
        msFiles: [],
        setMsFiles: () => {},
        hiddenContext: null,
        setHiddenContext: () => {},
        artifactContext: {},
        resolvedApprovalMode: "auto",
        hasUserSubmittedRef: { current: false },
      });
      const extraProps = {
        lastSentId: (chatSubmit as { lastSentId?: string | null }).lastSentId,
      } as Partial<React.ComponentProps<typeof Composer>>;
      return (
        <Composer
          threadId="t-goal"
          demoMode
          threadConfig={{
            config: { thread_id: "t-goal", workspace, data_roots: [] },
            loading: false,
            error: null,
            isReady: workspaceReady,
            setWorkspace: vi.fn(),
            createDemoWorkspace,
            addDataRoot: vi.fn(),
            refresh: vi.fn(),
          }}
          chatStarted={false}
          input={input}
          setInput={setInput}
          citedFiles={[]}
          removeCited={vi.fn()}
          skillPicker={{ menu: null, textareaRef: { current: null }, onCaretChange: vi.fn(), handleKeyDown: () => false, open: false }}
          contentBlocks={[]}
          removeBlock={vi.fn()}
          dropRef={{ current: null }}
          dragOver={false}
          handlePaste={vi.fn()}
          msFiles={[]}
          setMsFiles={vi.fn()}
          hiddenContext={null}
          setHiddenContext={vi.fn()}
          approvalInterrupt={null}
          isInteractiveMode={false}
          dock={{
            open: false,
            activeId: "workbench",
            widthFrac: 0.4,
            setWidthFrac: vi.fn(),
            setWidthPx: vi.fn(),
            openTab: vi.fn(),
            selectTab: vi.fn(),
            toggleTab: vi.fn(),
            close: vi.fn(),
            paramsFor: () => ({}),
            setParamsFor: vi.fn(),
            userSwitched: false,
          }}
          runningBadgeCount={0}
          handleSubmit={chatSubmit.handleSubmit}
          handleCancel={chatSubmit.handleCancel}
          {...extraProps}
        />
      );
    }

    render(<LangProvider><Harness /></LangProvider>);
    await userEvent.click(screen.getByRole("button", { name: "添加内容与选项" }));
    await userEvent.click(screen.getByRole("menuitemcheckbox", { name: /目标模式/ }));
    await userEvent.keyboard("{Escape}");
    expect(screen.getByTestId("goal-chip")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "发送" }));
    await vi.waitFor(() => expect(toast.error).toHaveBeenCalledTimes(1));
    expect(stream.submit).not.toHaveBeenCalled();
    expect(screen.getByTestId("goal-chip")).toBeInTheDocument();

    shouldFail = false;
    await userEvent.click(screen.getByRole("button", { name: "发送" }));
    await vi.waitFor(() => expect(stream.submit).toHaveBeenCalledTimes(1));
    expect(stream.submit.mock.calls[0][1]).toMatchObject({
      config: { configurable: { goal_objective: "Run search" } },
    });
    await vi.waitFor(() => expect(screen.queryByTestId("goal-chip")).toBeNull());
  });
});


describe("存在等待批准的中断时发送新消息 (P1-3)", () => {
  it("审批未处理时不发出新消息（须先批准或拒绝）", () => {
    (stream as any).interrupt = { value: { type: "params_review", approval_id: "ap-1", action: "review", tool_names: ["file_delete"] } };
    stream.messages = [
      {
        id: "ai-1",
        type: "ai",
        content: "",
        tool_calls: [{ id: "tc-1", name: "file_delete", args: { file_path: "victim.txt" } }],
      },
    ];
    expect(submit("t-pend", "/data/p")).toBeNull();
    expect(stream.submit).not.toHaveBeenCalled();
    (stream as any).interrupt = undefined;
  });
});

describe("message integrity and structured fields (L4 §5.1, §5.4)", () => {
  it("submits only the human message without forging tool responses on orphan calls", () => {
    stream.messages = [
      { id: "u-0", type: "human", content: "old question" },
      {
        id: "ai-orphan",
        type: "ai",
        content: "",
        tool_calls: [{ id: "tc-orphan", name: "bash", args: { cmd: "ls" } }],
      },
    ];
    submit("t-orphan", "/data/p");
    expect(stream.submit).toHaveBeenCalledTimes(1);
    const sent = stream.submit.mock.calls[0][0].messages as Array<{
      type: string;
      content: unknown;
      additional_kwargs?: Record<string, unknown>;
    }>;
    expect(sent).toHaveLength(1);
    expect(sent[0].type).toBe("human");
    expect(sent[0].additional_kwargs?.display_text).toBeUndefined();
    expect(JSON.stringify(sent)).not.toContain("Successfully handled tool call.");
  });

  it("writes node_context and display_text while keeping content byte-identical", () => {
    const setHiddenContext = vi.fn();
    const { result } = renderHook(() =>
      useChatSubmit({
        threadId: "t-node",
        workspaceReady: true,
        workspace: "/data/p",
        input: "  Explain this output  ",
        setInput: () => {},
        contentBlocks: [],
        setContentBlocks: () => {},
        msFiles: [],
        setMsFiles: () => {},
        hiddenContext: { node_id: "node-123", tool: "toppic", status: "COMPLETED" },
        setHiddenContext,
        artifactContext: {},
        resolvedApprovalMode: "auto",
        hasUserSubmittedRef: { current: false },
      }),
    );
    result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
    const sent = stream.submit.mock.calls[0][0].messages[0] as {
      content: Array<{ type: string; text: string }>;
      additional_kwargs?: Record<string, unknown>;
    };
    expect(sent.content).toEqual([
      {
        type: "text",
        text: "[context: user selected node node-123 (toppic, COMPLETED)]\nExplain this output",
      },
    ]);
    expect(sent.additional_kwargs).toMatchObject({
      node_context: { node_id: "node-123", tool: "toppic", status: "COMPLETED" },
      display_text: "Explain this output",
    });
    expect(setHiddenContext).toHaveBeenCalledWith(null);
  });

  it("writes upload_refs and display_text on MS file uploads while keeping content unchanged", () => {
    const { result } = renderHook(() =>
      useChatSubmit({
        threadId: "t-upload",
        workspaceReady: true,
        workspace: "/data/p",
        input: "",
        setInput: () => {},
        contentBlocks: [],
        setContentBlocks: () => {},
        msFiles: [{ id: "f1", filename: "sample.mzML", path: "data/sample.mzML", status: "done", progress: 100 }],
        setMsFiles: () => {},
        hiddenContext: null,
        setHiddenContext: () => {},
        artifactContext: {},
        resolvedApprovalMode: "auto",
        hasUserSubmittedRef: { current: false },
      }),
    );
    result.current.handleSubmit({ preventDefault() {} } as React.FormEvent);
    const sent = stream.submit.mock.calls[0][0].messages[0] as {
      content: Array<{ type: string; text: string }>;
      additional_kwargs?: Record<string, unknown>;
    };
    expect(sent.content).toEqual([
      {
        type: "text",
        text: "Uploaded mass spectrometry file available on the server.\nFilename: sample.mzML\nPath: data/sample.mzML\nUse this path only if it is the file the user is referring to.",
      },
    ]);
    expect(sent.additional_kwargs).toMatchObject({
      upload_refs: [{ filename: "sample.mzML", rel_path: "data/sample.mzML" }],
      display_text: "",
    });
  });
});
